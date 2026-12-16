# KV Cache Paging and Prefix Reuse for Long-Context LLMs

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/itsmekhoathekid/kv-cache-paging-prefix-reuse/blob/main/notebooks/kv_cache.ipynb)

Một chatbot nhận nhiều câu hỏi về cùng quy định đổi trả hàng. Lab đo riêng dung lượng KV theo chính sách cấp phát và độ trễ khi tái sử dụng phần đầu của prompt.

## 1. Chạy mô phỏng trên laptop

Dùng Python 3.10 trở lên. Mã chạy bằng thư viện chuẩn, từ thư mục gốc của repo.

```bash
git clone https://github.com/itsmekhoathekid/kv-cache-paging-prefix-reuse.git
cd kv-cache-paging-prefix-reuse
python3 -m unittest -v
python3 simulate.py
```

Đối chiếu [CSV mẫu](examples/simulation.csv). Bốn prompt 4.224 token, khối 16 token và giới hạn 8.192. Cấp trước cần 896 MiB, cấp dần cần 462 MiB ngay sau prefill. Khi mỗi chuỗi thêm một vị trí KV, bốn khối mới để trống 60 vị trí. Phép tính chỉ xét KV của các yêu cầu đang chạy, chưa dùng chung khối. Đây là dung lượng mô phỏng theo một chính sách đặt trước cụ thể, không đo bộ nhớ toàn tiến trình.

## 2. Đo bằng một GPU NVIDIA

Chọn một cách chạy. Dùng GPU riêng cho mỗi cặp so sánh. Chuẩn bị dung lượng ổ đĩa cho image, thư viện và trọng số. Trên Colab chọn GPU khả dụng rồi chạy notebook. Trên Linux có Docker, NVIDIA Container Toolkit và driver tương thích, dùng lệnh sau.

```bash
nvidia-smi
docker pull vllm/vllm-openai:v0.18.0
python3 benchmark.py --mode docker --out runs/smoke --n 4 --repeats 1
python3 benchmark.py --mode docker --out runs/full --n 32 --repeats 2
python3 report.py runs/full
```

Chế độ native tương ứng dùng môi trường ảo Linux và `pip install vllm==0.18.0 ninja` rồi chạy `python benchmark.py --mode native --out runs/full`. Mỗi lần chọn thư mục mới. Cổng 8765 chỉ nghe trên localhost của máy chạy lab. Docker sử dụng GPU 0 và volume kv-lab-model để lưu model. Không cần tài khoản riêng hay API key. Colab có thể không cấp GPU hoặc ngắt phiên. Lưu kết quả trước khi đóng.

### Thiết kế đối chứng

- Mỗi lần lặp khởi động hai engine lần lượt. Thứ tự tắt/bật đảo ở lượt kế tiếp. Giữ paging ở cả hai. Dùng FP16, eager, một GPU, tối đa 4 chuỗi đồng thời. Eager giúp giảm thời gian khởi động cho lab. Không dùng các số đo làm cam kết tốc độ sản xuất.
- Mỗi engine có một lượt khởi động riêng. Bốn nhóm tải kết hợp mức đồng thời 1 hoặc 4 với prefix chung hoặc thay đổi mã cửa hàng ở khối đầu. Dùng mã khác nhau giữa các nhóm để tách cache, không đổi câu hỏi giữa OFF và ON. Mỗi nhóm gửi một yêu cầu đầu tiên rồi gửi n yêu cầu khác nhau theo kiểu closed loop. Tách riêng dòng first. Đầu ra cố định 32 token, bỏ qua EOS chỉ phục vụ đo tải.
- Chạy thử với n=4 để phát hiện sự cố. Muốn đọc p95 nên chạy nhiều lượt với n lớn hơn, ví dụ n=60 và 3 lượt lặp. Đọc thay đổi giữa các lượt cạnh kết quả từng cặp. Mẫu quá ít làm p95 dao động mạnh. Chỉ diễn giải trên GPU đã đo.

### Đọc kết quả

- config.json ghi GPU, phiên bản và SHA-256 của dữ liệu. server-*.log chứa log từng tiến trình. requests.jsonl lưu thời gian theo yêu cầu. Không đưa log chưa rà soát lên GitHub.
- summary.csv ghi TTFT từ lúc gửi đến chunk có nội dung đầu tiên. p50/p95 dùng thứ hạng làm tròn lên. TPOT xấp xỉ bằng thời gian từ chunk nội dung đầu tới cuối chia cho 31. Một chunk có thể chứa nhiều token. Thông lượng là số token đầu ra thành công trên số giây cả đợt.
- Tính hit_rate bằng mức tăng hits chia mức tăng queries theo token qua /metrics. Ô trống nghĩa là thiếu số đếm hoặc mẫu số bằng 0. Kiểm tra thêm new_prefill_tokens, tổng thời gian xếp hàng, prefill và số preemption. Các bộ đếm có thể cập nhật trễ. Không dùng chung server với ứng dụng khác.
- paired.csv chỉ ghép hai nhóm repeat thành công tương ứng. Mức giảm TTFT (%) = 100 × (1 − ON/OFF). Kết quả âm nghĩa là chậm hơn. Kiểm tra đối chứng khác prefix khi diễn giải. Với lỗi khởi động, xem log, driver, bộ nhớ và phiên bản server trước khi chạy lại. Giữ nguyên hai nhánh khi đổi cấu hình.

## 3. Đọc số đo thật trên Colab T4

[Log 528 yêu cầu](examples/t4/requests.jsonl) · [Tổng hợp](examples/t4/summary.csv) · [Đối chiếu theo cặp](examples/t4/paired.csv) · [Cấu hình](examples/t4/config.json) · [Phiên bản mã đo](examples/t4/commit.txt)

Khách đầu tiên phải đợi máy đọc quy định. Khách tiếp theo dùng lại được bao nhiêu phần quy định còn tùy những token nằm trước câu hỏi. Đọc hai màu trong cùng một dòng. Mỗi dòng dùng 32 yêu cầu sau câu đầu. Lượt 1 tắt rồi bật cache, lượt 2 đổi thứ tự. Mỗi biểu đồ có thang thời gian riêng.

![TTFT p50 và p95 trên một T4 khi giữ nguyên hoặc thay đổi khối đầu tiên](examples/t4/ttft.png)

Với 4.096 token đầu chung trên tổng 4.224, mỗi nhóm 32 câu dùng lại 131.072 token trong số 135.168 token đầu vào. TTFT p50 giảm 91,03–92,79% tùy lượt và mức đồng thời. Khi thay mã cửa hàng trong khối đầu, tỷ lệ trúng bằng 0. Lúc này p50 dao động từ chậm hơn 2,93% đến nhanh hơn 0,91%. Mẫu có 32 câu lặp mỗi ô nên cần thận trọng khi đọc p95.

Lần đo dùng [commit 0140d76](https://github.com/itsmekhoathekid/kv-cache-paging-prefix-reuse/tree/0140d7630f690321f2c0435d6d05893ba8fb55cb) sau khi cài Ninja và thêm thư mục bin của môi trường ảo vào PATH trong Colab. Bản hiện tại đã tự xử lý hai bước đó. Máy chạy hai lượt đảo thứ tự với `--mode native --n 32 --repeats 2`. Có 16 câu đầu tiên và 512 câu lặp, 0 lỗi. Mỗi yêu cầu sinh 32 token. Các lần làm nóng máy dùng prefix riêng và được tách ra.

Đây là đo lường trên Colab với vLLM 0.18.0 và Qwen2.5-1.5B-Instruct FP16. Benchmark giữ paging ở cả hai nhánh. Dữ liệu phát hành chỉ gồm cấu hình, thời gian và các bộ đếm của tải giả lập. Docker được kiểm tra cách tạo lệnh, chưa đo trên máy chủ NVIDIA chạy Docker.

### Tự kiểm tra khi không có GPU

Từ thư mục vừa clone, dùng thư viện chuẩn để đối chiếu các dòng JSONL với bảng tổng hợp. Lệnh vẽ hình cuối cần thêm matplotlib.

```bash
python3 verify.py examples/t4
python3 -m pip install matplotlib
python3 plot.py examples/t4 ttft.png
```

Muốn so sánh với lần đo riêng, thay `examples/t4` bằng thư mục kết quả mới. Trong CSV, `rep=0` là lượt 1 và `rep=1` là lượt 2. Đối chiếu `phase=first` với `phase=repeat` trước khi đọc mức giảm p50. Một câu riêng không đủ để kết luận về độ trễ của cả nhóm.

## Dữ liệu và nguồn

[Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) có 28 lớp và 2 KV head mỗi lớp. File fixtures/returns.json chứa token ID giả lập theo định dạng hội thoại Qwen, 4.096 token chung và 128 token riêng. Client gửi ID trực tiếp qua /v1/completions để giữ độ dài. Muốn tạo lại, cài tokenizers==0.22.2 rồi chạy lệnh dưới đây.

```bash
curl -fL https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/resolve/989aa7980e4cf806f80c7fef2b1adb7bc71aa306/tokenizer.json -o /tmp/kv-tokenizer.json
python3 workload.py /tmp/kv-tokenizer.json
```

Tham khảo [PagedAttention](https://vllm.ai/blog/2023-06-20-vllm), [prefix caching](https://docs.vllm.ai/en/latest/features/automatic_prefix_caching/), [metrics](https://docs.vllm.ai/en/latest/usage/metrics/) và [Docker](https://docs.vllm.ai/en/stable/deployment/docker/).
