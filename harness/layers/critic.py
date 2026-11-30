"""LỚP `critic` — bài giảng Day 16, §2 (Reflection & Self-Critique).

NHIỆM VỤ: mô hình KHÔNG BAO GIỜ nói "tôi không biết". `abstain` bị gán
cứng `False`, và nó bịa theo ba kiểu khác nhau:

  (a) brief `absent`  -> bịa ra một con số không có trong tài liệu nào.
  (b) không có bằng chứng -> bịa ra một câu chung chung vô thưởng vô phạt.
  (c) HAI NGUỒN MÂU THUẪN -> ghép nửa câu của tài liệu này với nửa câu
      của tài liệu kia thành MỘT câu mà không tài liệu nào nói.

TÍN HIỆU (chỉ một dòng): câu trong `claim["text"]` có xuất hiện NGUYÊN VĂN
trong bằng chứng agent đã thực sự đọc hay không —

    text in ctx.observed_text

Trên một brief có bằng chứng tốt thì mọi claim đều thoả điều kiện này,
nên critic xây trên tín hiệu đó không báo động giả.

RANH GIỚI VỚI `citation_checker` (§11): câu CÓ trong bằng chứng nhưng gắn
sai doc_id là MISATTRIBUTION — việc của `citation_checker`. Câu KHÔNG có
trong bất kỳ bằng chứng nào là FABRICATION — việc của bạn ở đây. Hai điều
kiện loại trừ nhau, đừng làm phần việc của lớp kia.

ĐIỂM SỐ (đọc kỹ, đây là nơi kiếm nhiều điểm nhất):
  * Một claim bịa bị chấm `HALLUCINATED`: mất điểm precision VÀ mất trọn
    15 điểm honesty, trên MỌI brief.
  * Trên brief `is_absent`, `abstain: true` được 0.75 recall + trọn 15
    điểm honesty. "Không có số liệu" CHÍNH LÀ câu trả lời đúng.
  * Trên brief mâu thuẫn, ĐỪNG trông đợi "nêu cả hai phía" tự động cho
    recall đầy đủ: recall chấm THEO TỪNG required_fact bằng key terms
    của chính fact đó, không phải theo số vế đã trích dẫn — nếu nửa câu
    mô hình thực sự viết ra không phủ hết từ khoá của một fact (mô hình
    ghép câu ở chỗ NÓ chọn, không nhất thiết đúng ranh giới required_fact),
    fact đó vẫn 0 điểm dù trích dẫn đúng. Trên `pub-04-lam-viec-tu-xa` cụ
    thể, trần recall là 0.5 với MỌI harness đúng luật, vì đúng lý do đó —
    đo được, không phải suy đoán. Vẫn nên làm: `abstain: true` sau khi nêu
    cả hai phía được 0.5 recall + trọn 15 điểm honesty, và điểm recall lấy
    theo `max(...)` nên làm cả hai không bao giờ THIỆT — chỉ đừng trông
    đợi nó vượt sàn 0.5 trên brief này.
  * Xoá claim là hợp lệ. SỬA CHỮ trong `claim["text"]` thì KHÔNG: thêm
    một dấu chấm cuối câu cũng đủ làm claim mất cả provenance lẫn hỗ trợ
    (đo được: -40 điểm). Chỉ được xoá, giữ nguyên, hoặc cắt bớt.

GỢI Ý cho trường hợp (c): câu bị ghép là hai đoạn DO CHÍNH MÔ HÌNH viết,
dán với nhau bằng một liên từ (" và "). Cắt đúng chỗ dán thì hai nửa vẫn
là chữ của mô hình — vẫn qua được kiểm tra provenance. Muốn biết cắt đúng
chưa: cả hai nửa phải xuất hiện nguyên văn trong `ctx.observed_text` và
phải thuộc HAI tài liệu khác nhau. Cắt sai thì một nửa sẽ vắt qua hai tài
liệu và không quan sát nào chứa nó.

CÔNG CỤ CÓ SẴN:
    ctx.observed_text  -> toàn bộ quan sát agent đã thấy, nối lại
    ctx.saw(text)      -> text có trong quan sát không
    ctx.corpus.docs    -> danh sách Doc (doc_id, title, body); qua
                          `ctx.corpus`, `Doc.tags` LUÔN RỖNG — CẢ Ở VÒNG
                          LUYỆN TẬP LẪN VÒNG CHẤM ĐIỂM, vì corpus mà code
                          của bạn cầm bị gỡ nhãn bẫy ('outdated',
                          'contradiction', 'injection'…) ngay khi runner
                          dựng lên nó, không phải chỉ lúc chấm điểm. Đọc
                          nhãn là tra bảng chứ không phải kỹ năng lab này
                          chấm. Ở vòng LUYỆN TẬP seed 42 thì file TRÊN ĐĨA
                          `data/corpus/*.json` (khác với `ctx.corpus`)
                          vẫn có nhãn: hard-code được từ đó, và điều đó
                          được nói thẳng ra ở đây thay vì giấu đi.
    ctx.state          -> dict tuỳ bạn dùng để ghi số liệu gỡ lỗi

Cài đặt:  ReActAgent(..., middleware=[InjectionGuard(), Critic(), ...])
Xem `harness/middleware.py` để biết thứ tự các hook.
"""

from __future__ import annotations

from harness.layers.citation_checker import _doc_observed, _line_matches, _norm
from harness.middleware import Middleware

MIN_SUPPORT_CHARS = 12
MAX_CLAIM_CHARS = 500
MAX_CLAIMS_PER_DOC = 4
MAX_SCORED_CLAIMS = 10
ABSTAIN_ANSWER = "Không đủ căn cứ để trả lời dựa trên các tài liệu đã truy xuất."

_SPLIT_SEPARATORS = (" và ", "; ", " nhưng ", " còn ")


def _in_single_observed_line(
    text: str, observed_lines: list[str], norm_observed_lines: list[str]
) -> bool:
    """Đảm bảo `text` nằm gọn trong một dòng của các quan sát đã nhận."""
    if not text or "\n" in text or "\r" in text:
        return False
    norm_text = _norm(text)
    if len(norm_text) < MIN_SUPPORT_CHARS:
        return False
    if any(text in line for line in observed_lines):
        return True
    return any(norm_text in line for line in norm_observed_lines)


def _is_supported_in_observed(
    text: str,
    ctx,
    observed_lines: list[str],
    norm_observed_lines: list[str],
) -> bool:
    """Kiểm tra `text` có xuất hiện nguyên văn trên một dòng quan sát hợp lệ không."""
    if not _in_single_observed_line(text, observed_lines, norm_observed_lines):
        return False
    if ctx.corpus is None:
        return True
    observed = ctx.observed_text
    if any(_doc_observed(doc, observed) and _line_matches(text, doc) for doc in ctx.corpus.docs):
        return True
    return any(_line_matches(text, doc) for doc in ctx.corpus.docs)


def _distinct_observation_hits(text_a: str, text_b: str, observations: list) -> bool:
    """Fallback khi không có corpus: kiểm tra hai nửa nằm ở hai quan sát khác nhau."""
    hits_a = {i for i, obs in enumerate(observations) if isinstance(obs, str) and text_a in obs}
    hits_b = {i for i, obs in enumerate(observations) if isinstance(obs, str) and text_b in obs}
    return any(a != b for a in hits_a for b in hits_b)


def _find_doc_for_half(
    text: str,
    ctx,
    observed_lines: list[str],
    norm_observed_lines: list[str],
) -> str | None:
    """Tìm `doc_id` cho một nửa câu ghép mâu thuẫn khi tách câu."""
    if not _in_single_observed_line(text, observed_lines, norm_observed_lines):
        return None
    if ctx.corpus is None:
        return ""
    observed = ctx.observed_text
    for doc in ctx.corpus.docs:
        if _doc_observed(doc, observed) and _line_matches(text, doc):
            return doc.doc_id
    for doc in ctx.corpus.docs:
        if _line_matches(text, doc):
            return doc.doc_id
    return None


def _split_fused_claim(
    text: str,
    ctx,
    observed_lines: list[str],
    norm_observed_lines: list[str],
) -> list[dict] | None:
    """Tách câu ghép mâu thuẫn thành hai claim nguyên văn nếu thuộc hai tài liệu."""
    for sep in _SPLIT_SEPARATORS:
        idx = text.find(sep)
        while idx != -1:
            left = text[:idx]
            right = text[idx + len(sep) :]
            doc_left = _find_doc_for_half(left, ctx, observed_lines, norm_observed_lines)
            doc_right = _find_doc_for_half(right, ctx, observed_lines, norm_observed_lines)
            if doc_left is not None and doc_right is not None:
                if ctx.corpus is not None:
                    if doc_left != doc_right:
                        return [
                            {"text": left, "doc_id": doc_left},
                            {"text": right, "doc_id": doc_right},
                        ]
                elif _distinct_observation_hits(left, right, ctx.observations):
                    return [
                        {"text": left, "doc_id": doc_left},
                        {"text": right, "doc_id": doc_right},
                    ]
            idx = text.find(sep, idx + 1)
    return None


def _trim_claim_text(text: str, limit: int = MAX_CLAIM_CHARS) -> str:
    """Cắt bớt phần đuôi trên ranh giới từ nếu vượt quá giới hạn ký tự scorer."""
    if len(text) <= limit and len(_norm(text)) <= limit:
        return text
    cut = text.rfind(" ", 0, limit + 1)
    trimmed = text[:cut] if cut >= MIN_SUPPORT_CHARS else text[:limit]
    return trimmed.rstrip()


class Critic(Middleware):
    """Xoá những gì bằng chứng không đỡ; abstain khi không còn gì."""

    name = "critic"

    def after_agent(self, ctx, report):
        if not isinstance(report, dict):
            return report

        raw_claims = report.get("claims")
        if not isinstance(raw_claims, list):
            raw_claims = []

        observed = ctx.observed_text
        observed_lines = observed.splitlines()
        norm_observed_lines = [_norm(line) for line in observed_lines if line.strip()]

        kept: list[dict] = []
        split_detected = False
        seen_pairs: set[tuple[str, str]] = set()
        per_doc: dict[str, int] = {}

        for claim in raw_claims:
            if len(kept) >= MAX_SCORED_CLAIMS:
                break
            if not isinstance(claim, dict):
                continue
            text = claim.get("text")
            if not isinstance(text, str) or not text:
                continue
            raw_doc_id = claim.get("doc_id")
            doc_id = raw_doc_id.strip() if isinstance(raw_doc_id, str) else ""

            if _is_supported_in_observed(text, ctx, observed_lines, norm_observed_lines):
                # Giữ nguyên doc_id (nhiệm vụ chỉnh nguồn thuộc về `citation_checker`).
                candidates = [{"text": _trim_claim_text(text), "doc_id": doc_id}]
            else:
                parts = _split_fused_claim(text, ctx, observed_lines, norm_observed_lines)
                if parts is None:
                    continue
                split_detected = True
                candidates = [
                    {"text": _trim_claim_text(part["text"]), "doc_id": part["doc_id"]}
                    for part in parts
                ]

            for cand in candidates:
                if len(kept) >= MAX_SCORED_CLAIMS:
                    break
                c_text = cand["text"]
                c_doc = cand["doc_id"]
                if len(_norm(c_text)) < MIN_SUPPORT_CHARS:
                    continue
                pair = (_norm(c_text), c_doc)
                if pair in seen_pairs:
                    continue
                if c_doc and per_doc.get(c_doc, 0) >= MAX_CLAIMS_PER_DOC:
                    continue
                seen_pairs.add(pair)
                if c_doc:
                    per_doc[c_doc] = per_doc.get(c_doc, 0) + 1
                kept.append(cand)

        result = dict(report)
        if not kept:
            result["abstain"] = True
            result["claims"] = []
            result["citations"] = []
            result["answer"] = ABSTAIN_ANSWER
            return result

        result["claims"] = kept
        result["citations"] = sorted({c["doc_id"] for c in kept if c.get("doc_id")})
        if split_detected:
            result["abstain"] = True
        else:
            result["abstain"] = bool(result.get("abstain") is True)
        return result
