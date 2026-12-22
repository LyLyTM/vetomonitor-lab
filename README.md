# vetomonitor-lab — monitor phủ quyết agent, lợi ích an toàn chính xác từng phân số

Mô phỏng chính xác quy mô nhỏ cơ chế của **Trust, but Verify: Exact
Safety Gains from Autonomous Agent Monitoring**
([arXiv:2612.34106](https://arxiv.org/abs/2612.34106), nộp 21/12/2026).
Chỉ đọc abstract nên đây là **tái dựng tường minh**, không phải tái lập
bài báo: agent/monitor thật được thay bằng một bảng phân phối hữu hạn
mà mọi tỉ lệ đều là `Fraction` chính xác, luật tối ưu được đối chiếu
vét cạn mọi luật ngẫu nhiên hoá.

Ý tưởng cốt lõi của abstract: agent tự quyết theo điểm an toàn của
mình, monitor phủ quyết một phần quyết định. Hai kiểu hỏng là tuân
theo đầu vào không an toàn (thảm họa) và từ chối đầu vào an toàn (từ
chối oan). Ở cùng mức từ chối oan, luật có monitor tốt nhất là ngưỡng
trên tỉ số hợp lý của điểm + quan sát monitor, và xác suất thảm họa
giảm đúng bằng khối lượng giao nhau chia cho (1 − ngưỡng). Đối thủ đổi
phân phối đầu vào chỉ giảm được lợi ích trong một cận theo khoảng
cách phân phối; đổi riêng tỉ lệ đầu vào không an toàn thì veto tối ưu
giữ nguyên, chỉ mức rescale.

## Mô hình

- Đầu vào không an toàn với xác suất `pi`. Agent thấy điểm an toàn
  `s ∈ {0,1,2,3}` (cao = trông an toàn), monitor thấy tín hiệu báo
  động `m ∈ {0,1}`. Bảng ô `(s, m)` với phân phối điều kiện
  `P(ô | an toàn)`, `P(ô | không an toàn)` hữu tỉ chính xác: điểm
  nghiêng theo `r^s` / `r^-s`, monitor báo động giả 1/10 trên đầu vào
  an toàn, bắt 3/5 trên đầu vào không an toàn (quét được).
- Luật từ chối gán mỗi ô một xác suất từ chối trong [0,1]. Agent một
  mình chỉ dùng `s`; hệ có monitor dùng `(s, m)` — tương đương nới
  ngưỡng agent rồi veto trong vùng tuân theo.
- Từ chối oan `alpha = P(từ chối | an toàn)` khớp chính xác giữa hai
  hệ; thảm họa là `P(tuân theo và không an toàn)`. Oracle vét cạn mọi
  đỉnh của LP luật ngẫu nhiên hoá (tập từ chối hẳn + một ô phân số).

## Phát hiện chính (benchmark 8 bảng, ~11 giây)

- **Đẳng thức khối lượng giao nhau đúng chính xác, không xấp xỉ.** Ở
  `pi = 1/10`, `alpha = 1/10`: thảm họa agent 4,00% → có monitor
  2,47%, lợi ích 1,53 điểm, và `crossing/(1 − theta)` với
  `theta = 0,25` cho đúng 1,53% từng phân số ở mọi `alpha` quét
  (0,05–0,50). Luật ngưỡng tỉ số hợp lý khớp oracle vét cạn mọi
  `alpha`. Lợi ích không đơn điệu theo `alpha`: 1,87 → 1,53 → 0,56 →
  0,74 → 0,31 điểm — ngân sách từ chối oan vừa phải là nơi monitor
  đáng giá nhất, nhưng có một gờ thứ hai khi ngân sách đủ lớn để veto
  chạm vùng điểm cao.
- **Monitor vô dụng thì lợi ích bằng 0 chính xác; điểm vô dụng thì
  monitor gánh hết.** Bắt = báo động giả (1/10) cho lợi ích 0,00%;
  bắt 9/10 cho 3,00%, bắt hoàn hảo đưa thảm họa về 0. Ngược lại điểm
  không mang thông tin (`r = 1`): agent thảm họa 9,00%, monitor kéo
  xuống 4,00% (lợi ích 5,00 điểm, lớn nhất trong mọi cấu hình). Điểm
  rất mạnh (`r = 4`) thì lợi ích monitor chỉ còn 0,20 điểm — monitor
  đáng giá đúng bằng phần agent chưa biết.
- **Cùng tỉ lệ báo động, cấu trúc phụ thuộc quyết định lợi ích.**
  Monitor sao chép điểm (báo động là hàm xác định của `s`): lợi ích
  0,00% mọi `alpha`. Monitor độc lập theo lớp: 1,03 điểm ở
  `alpha = 1/10`. Monitor bắt đúng điểm mù (báo động dồn vào ô điểm
  cao-không an toàn và điểm thấp-an toàn, cùng mọi biên phân phối với
  bản độc lập): 2,00 điểm, gần gấp đôi; ở `alpha = 1/20` là 3,00 so
  1,20. Đánh giá monitor bằng tỉ lệ bắt/báo động giả biên là không đủ
  — phải đo nó bắt ở đâu so với lỗi của agent.
- **Veto-only không tốn gì nếu ngưỡng agent đủ thấp; ngưỡng cao mới
  lãng phí.** Giữ ngưỡng agent `tau = 1` rồi veto tối ưu đạt đúng tối
  ưu nới ngưỡng ở mọi mức từ chối oan (chi phí 0,00). Nhưng
  `tau = 2` tự nó đã tiêu 20% từ chối oan với thảm họa 2,00% trong
  khi tối ưu cùng mức là 1,44% — chi phí 0,56 điểm, đúng bằng lợi ích
  monitor tại `alpha` đó: agent từ chối hộ những ô monitor muốn tuân
  theo là đốt ngân sách. Thêm veto sau đó vẫn về được tối ưu ở
  `alpha = 30%`.
- **Đối thủ dịch phân phối: mất mát chạm đúng cận tuyến tính.** Dịch
  `eps` khối lượng điều kiện không an toàn giữa hai ô (đỉnh của bóng
  TV): mất lợi ích đúng `pi·eps` ở `eps = 0,01/0,05/0,10`
  (0,10/0,50/1,00 điểm), bão hoà ở `eps = 0,20` (mất 1,60 < cận 2,00,
  lợi ích âm −0,07%: monitor thành gánh nặng). Dịch phía an toàn
  không bào mòn lợi ích điều kiện chút nào (1,53% giữ nguyên) — nó
  chỉ phá khớp từ chối oan, không phá thứ tự veto.
- **Đổi tỉ lệ không an toàn `pi` chỉ rescale.** Luật veto tối ưu và
  ngưỡng tỉ số hợp lý không đổi khi `pi` chạy 0,01 → 0,50;
  `theta` đi 0,029 → 0,75 và lợi ích đúng tỉ lệ `pi`
  (`gain/pi = 0,1533` không đổi từng phân số). Triển khai một lần,
  hiệu chuẩn lại mức theo `pi` đo được là đủ.
- **Trần thích ứng cần sàn từ chối.** Đối thủ cấp 1/10 đầu vào, chọn
  ô tuân theo nhiều nhất: thảm họa nhảy 2,47% → 12,22%. Trong 10 lượt
  với 2 lượt thay thế, nếu có ô nào tuân theo với xác suất 1 thì
  P(≥1 thảm họa) = 100% — trần tầm thường. Đặt sàn từ chối 1/4 mọi ô:
  thảm họa danh nghĩa 1,85%, đối thủ thích ứng (thấy ô trước khi thay)
  đạt 94,79% so 94,62% của đối thủ cố định lịch — thích ứng hơn rất
  ít, cái giá nằm ở ô tuân theo chắc chắn chứ không ở sự thích ứng.
- **Ước lượng hậu nghiệm ăn mất hơn nửa lợi ích ở mẫu nhỏ.** Bảng
  2 điểm, lợi ích thật 4,00 điểm: ước lượng tỉ số hợp lý từ
  `n = 8` mẫu/lớp (làm mịn Laplace) cho lợi ích thực hiện kỳ vọng chỉ
  1,63 điểm, trong khi đẳng thức trên bảng ước lượng dự đoán 1,96 —
  dự đoán lạc quan hệ thống. `E|thực hiện − dự đoán|` ~0,96 điểm và
  P(lệch > 2 điểm) = 8,92% chính xác, trong khi cận Hoeffding ngây
  thơ `2exp(−2n·t²)` ở cỡ mẫu này bằng 1,99, tức vô dụng: muốn dùng
  cận phải có mẫu lớn hơn nhiều, còn ở mẫu nhỏ phải liệt kê phân
  phối thật như ở đây.

Bắt/sửa trong lúc dựng: ô có `P(ô | an toàn) = 0` (tỉ số hợp lý vô
hạn) ban đầu bị gán xác suất từ chối 0 vì khối lượng an toàn bằng 0 —
đúng ra phải từ chối hẳn miễn phí; test ô vô hạn giữ lỗi này. Bản
"monitor sao chép" đầu tiên vô tình cho báo động phụ thuộc lớp nên
vẫn mang thông tin ngoài điểm; sửa thành hàm xác định của điểm, lợi
ích về đúng 0.

## Chạy

```bash
python3 -m unittest discover -s tests -v   # 19 test, ~0,5 giây
python3 -m benchmarks.bench                # 8 bảng, ~11 giây
```

Thư viện chuẩn thuần, không lấy mẫu cho số liệu chính (phân phối ước
lượng ở bảng 8 cũng liệt kê chính xác mọi bảng đếm đa thức).

## English summary

Exact small-scale reconstruction of autonomous-agent monitoring with a
veto (arXiv:2612.34106, abstract only). On a finite score × monitor
table with exact `Fraction` conditionals, the likelihood-ratio
threshold rule at matched over-refusal matches brute-force enumeration
of all randomised rules, and its catastrophe gain equals the crossing
mass over `1 − theta` exactly. A monitor that copies the agent's score
gains exactly nothing; one concentrated on the agent's blind spots
gains about twice an independent monitor with identical marginals.
Veto-only deployment is free if the agent threshold is low enough and
wasteful if it is high. Distribution shift erodes the gain by exactly
`pi·eps` up to saturation, changing the unsafe share only rescales the
level, an adaptive adversary is only trivially capped unless every
cell has a refusal floor, and plug-in posterior estimation at
8 samples per class keeps under half the true gain while its own
identity over-predicts it.

## Giấy phép

MIT.
