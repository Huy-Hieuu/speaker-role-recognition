"""Generate reproducible synthetic Vietnamese call-center conversations.

    python -m scripts.generate_synthetic_data [--count 200] [--seed 13]

Writes data/synthetic/{train,val,test}.jsonl (70/15/15 per scenario). Every
conversation's text is unique across all splits. The conversations come from
templates, so phrasing is shared between splits: high scores on the synthetic
test split do not show that a model generalizes to real calls.
"""

from __future__ import annotations

import argparse
import random

from src.data import SYNTHETIC_DIR, write_jsonl

SCENARIOS = ("billing", "cancellation", "complaint", "order_status", "tech_support")
SPLIT_FRACTIONS = (("train", 0.70), ("val", 0.15), ("test", 0.15))

AGENT_NAMES = ("Lan", "Hùng", "Mai", "Tuấn", "Thảo", "Minh", "Ngọc", "Phương", "Quân", "Vy")
CUSTOMER_NAMES = ("Nam", "Hoa", "Bình", "Trang", "Dũng", "Linh", "Khoa", "Hạnh", "Sơn", "Yến")
COMPANIES = ("VietNet", "Sao Mai Telecom", "ShopNhanh", "Điện máy Phú An", "FiberOne")
MONTHS = tuple(f"tháng {m}" for m in range(1, 13))
PRODUCTS = ("tai nghe bluetooth", "nồi chiên không dầu", "điện thoại", "máy lọc nước", "bàn phím", "quạt điều hòa")
SERVICES = ("gói internet cáp quang", "gói cước di động", "gói truyền hình", "gói combo internet và truyền hình")

GREETINGS = (
    "Dạ {company} xin chào, em tên là {agent}, em có thể hỗ trợ gì cho {ho} ạ?",
    "Tổng đài {company} xin nghe, em là {agent} ạ. {Ho} cần em hỗ trợ việc gì ạ?",
    "Dạ em chào {ho}, em là {agent} của tổng đài {company}, em giúp gì được cho {ho} ạ?",
    "Xin chào quý khách, em {agent} ở {company} đây ạ. Hôm nay {ho} cần hỗ trợ gì ạ?",
)
CUSTOMER_OPENERS = (
    "Alo, có phải tổng đài {company} không em?",
    "Alo em ơi, cho tôi hỏi đây có phải bên {company} không?",
    "Alo, {company} phải không ạ?",
)
AGENT_AFTER_OPENER = (
    "Dạ đúng rồi ạ, em là {agent} ở tổng đài {company}, {ho} cần hỗ trợ gì ạ?",
    "Dạ vâng, {company} xin nghe, em tên {agent}, em có thể giúp gì cho {ho} ạ?",
)
VERIFY = (
    "Dạ {ho} vui lòng cho em xin số điện thoại đăng ký và họ tên được không ạ?",
    "Dạ để em kiểm tra, {ho} đọc giúp em số điện thoại đăng ký dịch vụ ạ?",
    "Dạ vâng, cho em xin họ tên và số điện thoại của {ho} để em tra cứu ạ?",
)
GIVE_INFO = (
    "Tôi tên {customer}, số điện thoại là {phone}.",
    "Số của mình là {phone}, tên {customer} nhé.",
    "Tên tôi là {customer}, số {phone} em nhé.",
    "{phone}, tên {customer}.",
)
CHECKING = (
    "Dạ em cảm ơn {ho}, {ho} chờ em một chút để em kiểm tra ạ.",
    "Dạ vâng, {ho} vui lòng giữ máy, em kiểm tra thông tin ngay ạ.",
    "Dạ em đã nhận được thông tin, em xin phép kiểm tra trong giây lát ạ.",
)
THANKS = (
    "Ừ được rồi, cảm ơn em nhé.",
    "Vậy là ổn rồi, cảm ơn em.",
    "Được, tôi hiểu rồi. Cảm ơn em nhiều.",
    "Ok em, vậy thôi nhé.",
)
CLOSINGS = (
    "Dạ không có gì ạ. Cảm ơn {ho} đã gọi đến {company}, chúc {ho} một ngày tốt lành ạ.",
    "Dạ vâng, nếu cần hỗ trợ thêm {ho} cứ gọi lại tổng đài ạ. Em chào {ho} ạ.",
    "Dạ cảm ơn {ho} đã liên hệ, chúc {ho} buổi tối vui vẻ ạ.",
)
EXTRA_CUSTOMER = (
    "Mà lần sau có bị nữa thì tôi gọi số này luôn đúng không em?",
    "Tôi có cần làm gì thêm không?",
    "Bao lâu thì xong vậy em?",
    "Có mất phí gì không em?",
)
EXTRA_AGENT = (
    "Dạ đúng rồi ạ, {ho} cứ gọi số tổng đài này, bên em hỗ trợ hai mươi bốn trên bảy ạ.",
    "Dạ {ho} không cần làm gì thêm ạ, bên em sẽ xử lý và nhắn tin xác nhận cho {ho} ạ.",
    "Dạ khoảng hai mươi bốn giờ làm việc là xong ạ, em sẽ cập nhật cho {ho} qua tin nhắn ạ.",
    "Dạ hoàn toàn miễn phí ạ, {ho} yên tâm ạ.",
)

ISSUES = {
    "billing": (
        (
            "Hóa đơn {month} của tôi sao lại lên tới {amount} vậy em, mọi khi chỉ có hai trăm nghìn thôi?",
            "Tôi muốn hỏi về hóa đơn {month}, sao bị tính thêm tiền vậy?",
            "Cho tôi hỏi tại sao tháng này bị trừ {amount} trong tài khoản?",
        ),
        (
            "Dạ em thấy trong {month} có phát sinh phí dịch vụ giá trị gia tăng ạ. {Ho} có đăng ký dịch vụ nào thêm không ạ?",
            "Dạ hóa đơn {month} có thêm cước gọi quốc tế ạ. {Ho} có gọi ra nước ngoài không ạ?",
        ),
        (
            "Tôi có đăng ký gì đâu, tôi muốn được hoàn tiền.",
            "Không em, tôi không gọi quốc tế bao giờ. Sao lại tính tiền tôi?",
            "Tôi không biết, chắc là bị đăng ký nhầm. Giúp tôi kiểm tra với.",
        ),
        (
            "Dạ em đã hủy dịch vụ đó và gửi yêu cầu hoàn {amount} vào kỳ cước sau cho {ho} ạ.",
            "Dạ em xin lỗi {ho} vì sự bất tiện, em đã ghi nhận khiếu nại và bên em sẽ điều chỉnh hóa đơn trong ba ngày ạ.",
        ),
    ),
    "cancellation": (
        (
            "Tôi muốn hủy {service} đang dùng.",
            "Mình muốn cắt {service} từ tháng sau em ạ.",
            "Tôi cần hủy hợp đồng {service}, làm sao vậy em?",
        ),
        (
            "Dạ {ho} cho em hỏi lý do {ho} muốn hủy dịch vụ được không ạ?",
            "Dạ em rất tiếc ạ. {Ho} có thể chia sẻ lý do để bên em cải thiện không ạ?",
        ),
        (
            "Tôi chuyển nhà rồi, chỗ mới không dùng được.",
            "Giá cao quá mà mạng thì chậm, tôi chuyển sang nhà mạng khác.",
            "Tôi đi công tác dài ngày nên không dùng nữa.",
        ),
        (
            "Dạ bên em đang có ưu đãi giảm ba mươi phần trăm nếu {ho} tiếp tục sử dụng, {ho} có muốn cân nhắc không ạ?",
            "Dạ em đã ghi nhận yêu cầu hủy, nhân viên kỹ thuật sẽ đến thu hồi thiết bị trong tuần này ạ.",
        ),
    ),
    "complaint": (
        (
            "Tôi gọi để phản ánh, nhân viên giao hàng của bên em thái độ rất tệ.",
            "Tôi muốn khiếu nại, kỹ thuật viên hẹn đến mà không đến, tôi chờ cả buổi.",
            "Em ơi tôi bực lắm rồi, tôi đã gọi ba lần mà chưa ai xử lý.",
        ),
        (
            "Dạ em thành thật xin lỗi {ho} ạ. {Ho} cho em xin thời gian và địa chỉ cụ thể được không ạ?",
            "Dạ em rất xin lỗi vì trải nghiệm không tốt này ạ. {Ho} có nhớ mã phiếu yêu cầu không ạ?",
        ),
        (
            "Hôm qua lúc ba giờ chiều, ở quận Bình Thạnh.",
            "Mã phiếu là {order}, tôi gửi từ tuần trước rồi.",
            "Tôi không nhớ mã, mà sao lần nào cũng phải đọc lại từ đầu vậy?",
        ),
        (
            "Dạ em đã chuyển khiếu nại lên bộ phận quản lý, trong hai mươi bốn giờ sẽ có người liên hệ lại {ho} ạ.",
            "Dạ em đã ưu tiên phiếu của {ho}, kỹ thuật viên sẽ đến trong sáng mai và bên em tặng {ho} một tháng cước ạ.",
        ),
    ),
    "order_status": (
        (
            "Tôi đặt cái {product} từ tuần trước mà chưa thấy giao.",
            "Cho tôi hỏi đơn hàng {order} của tôi đang ở đâu rồi?",
            "Mình đặt {product} mà ứng dụng cứ báo đang xử lý, sao lâu vậy em?",
        ),
        (
            "Dạ {ho} cho em xin mã đơn hàng để em kiểm tra ạ?",
            "Dạ {ho} đặt hàng qua ứng dụng hay trang web ạ? {Ho} có mã đơn không ạ?",
        ),
        (
            "Mã đơn là {order}.",
            "Tôi đặt trên ứng dụng, mã {order} nhé.",
            "Mình không nhớ mã, đặt bằng số điện thoại này luôn.",
        ),
        (
            "Dạ đơn {order} đang ở kho trung chuyển, dự kiến giao cho {ho} vào ngày mai ạ.",
            "Dạ đơn của {ho} bị trễ do hết hàng tạm thời, bên em sẽ giao trong ba ngày và miễn phí vận chuyển ạ.",
        ),
    ),
    "tech_support": (
        (
            "Mạng nhà tôi bị mất từ sáng đến giờ, không vào được gì cả.",
            "Wifi nhà mình chập chờn quá, xem phim cứ bị đứng.",
            "Truyền hình của tôi báo lỗi mất tín hiệu, giúp tôi với.",
        ),
        (
            "Dạ {ho} kiểm tra giúp em đèn trên modem đang màu gì ạ?",
            "Dạ {ho} thử rút điện modem khoảng một phút rồi cắm lại giúp em được không ạ?",
        ),
        (
            "Đèn đỏ nhấp nháy em ơi.",
            "Tôi rút ra cắm lại rồi mà vẫn vậy.",
            "Đèn xanh hết nhưng vẫn không vào mạng được.",
        ),
        (
            "Dạ em thấy đường truyền khu vực {ho} đang bảo trì, dự kiến hai giờ nữa sẽ có mạng lại ạ.",
            "Dạ em đã tạo phiếu {order}, kỹ thuật viên sẽ liên hệ và đến kiểm tra trong hôm nay ạ.",
        ),
    ),
}


def _fill(template: str, slots: dict[str, str]) -> str:
    return template.format(**slots)


def generate_conversation(scenario: str, rng: random.Random) -> list[dict]:
    ho = rng.choice(("anh", "chị"))
    slots = {
        "ho": ho,
        "Ho": ho.capitalize(),
        "agent": rng.choice(AGENT_NAMES),
        "customer": rng.choice(CUSTOMER_NAMES),
        "company": rng.choice(COMPANIES),
        "month": rng.choice(MONTHS),
        "product": rng.choice(PRODUCTS),
        "service": rng.choice(SERVICES),
        "phone": "0" + "".join(str(rng.randrange(10)) for _ in range(9)),
        "order": "DH" + "".join(str(rng.randrange(10)) for _ in range(6)),
        "amount": f"{rng.randrange(25, 95) * 10} nghìn đồng",
    }
    issue, probe, answer, resolution = ISSUES[scenario]
    turns: list[tuple[str, str]] = []
    if rng.random() < 0.25:
        turns += [("customer", rng.choice(CUSTOMER_OPENERS)), ("agent", rng.choice(AGENT_AFTER_OPENER))]
    else:
        turns.append(("agent", rng.choice(GREETINGS)))
    turns.append(("customer", rng.choice(issue)))
    if rng.random() < 0.7:
        turns += [("agent", rng.choice(VERIFY)), ("customer", rng.choice(GIVE_INFO)), ("agent", rng.choice(CHECKING))]
    turns += [
        ("agent", rng.choice(probe)),
        ("customer", rng.choice(answer)),
        ("agent", rng.choice(resolution)),
    ]
    if rng.random() < 0.5:
        extra = rng.randrange(len(EXTRA_CUSTOMER))
        turns += [("customer", EXTRA_CUSTOMER[extra]), ("agent", EXTRA_AGENT[extra])]
    turns += [("customer", rng.choice(THANKS)), ("agent", rng.choice(CLOSINGS))]
    merged: list[dict] = []
    for role, template in turns:
        text = _fill(template, slots)
        if merged and merged[-1]["role"] == role:
            merged[-1]["text"] += " " + text
        else:
            merged.append({"role": role, "text": text})
    return merged


def generate_dataset(count: int = 200, seed: int = 13) -> dict[str, list[dict]]:
    """Stratified train/val/test splits with no duplicated conversation text."""
    if count % len(SCENARIOS):
        raise ValueError(f"count must be a multiple of {len(SCENARIOS)}")
    rng = random.Random(seed)
    seen: set[str] = set()
    splits: dict[str, list[dict]] = {name: [] for name, _ in SPLIT_FRACTIONS}
    per_scenario = count // len(SCENARIOS)
    for scenario in SCENARIOS:
        conversations = []
        while len(conversations) < per_scenario:
            turns = generate_conversation(scenario, rng)
            key = "\n".join(turn["text"] for turn in turns)
            if key not in seen:
                seen.add(key)
                conversations.append(turns)
        rng.shuffle(conversations)
        start = 0
        for index, (name, fraction) in enumerate(SPLIT_FRACTIONS):
            stop = per_scenario if index == len(SPLIT_FRACTIONS) - 1 else start + round(per_scenario * fraction)
            for number, turns in enumerate(conversations[start:stop]):
                splits[name].append(
                    {"id": f"{scenario}-{name}-{number:03d}", "scenario": scenario, "split": name, "turns": turns}
                )
            start = stop
    return splits


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--out-dir", default=str(SYNTHETIC_DIR))
    args = parser.parse_args()
    for name, rows in generate_dataset(args.count, args.seed).items():
        path = f"{args.out_dir}/{name}.jsonl"
        write_jsonl(path, rows)
        print(f"{name}: {len(rows)} conversations -> {path}")


if __name__ == "__main__":
    main()
