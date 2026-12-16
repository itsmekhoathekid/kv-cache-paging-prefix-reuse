"""Deterministic synthetic return-policy chats. Only rebuilding needs tokenizers."""
from pathlib import Path
import json, hashlib

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
FIXTURE = ROOT / "fixtures" / "returns.json"
BLOCK, CONTEXT, OUTPUT = 16, 8192, 32
KV_BYTES = 2 * 28 * 2 * 128 * 2  # K,V; layers; KV heads; head dim; FP16
COUNT = 128

def build(path):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(path))
    def enc(text):
        return tok.encode(text, add_special_tokens=False).ids

    def fit(text, end, size):
        # Fill only between complete sentences and the role boundary.
        ids, tail = enc(text), enc(end)
        for sentence in ([" Xin cảm ơn cửa hàng đã hỗ trợ. Tôi chưa từng làm thủ tục đổi trả trước đây.", " Nhờ bạn hướng dẫn giúp.", " Cảm ơn."] if size==128 else [" Use the order date only when there is no delivery record.", " If a receipt is missing, ask for the order number.", " Note any exception.", " Be concise.", " Thanks."]):
            if len(ids)+len(enc(sentence))+len(tail)<=size:
                ids += enc(sentence)
        gap = size - len(ids) - len(tail)
        assert 0 <= gap <= 128, gap
        return ids + [enc(" .")[0]] * gap + tail

    policy = ("<|im_start|>system\nStore 000. You help customers of a demo store. Answer in Vietnamese. "
              "Use the policy for the named category. Ask for missing details. "
              "For delayed deliveries count days from actual delivery. For a defective item "
              "request a photo and provide a prepaid shipping label.\n")
    for n in range(1,200):
        rule = (f"Category {n:03d}. Accept returns within {7 + n % 4 * 7} days of receipt. "
                f"Check the order number and the packaging. Offer {'a refund' if n%2 else 'an exchange'} "
                "after inspection. Do not ask for payment card information.\n")
        if len(enc(policy + rule + "<|im_end|>\n")) > 4096:
            break
        policy += rule
    prefix = fit(policy, "<|im_end|>\n",4096)
    suffixes, starts = [], []
    for i in range(COUNT):
        question = ("Đơn hàng đến trễ năm ngày. Tôi có thể trả lại trong bao lâu?"
                    if i%2==0 else "Sản phẩm bị lỗi khi mở hộp. Tôi cần gửi bằng chứng gì?")
        text = (f"<|im_start|>user\nOrder {i:03d}, category {i%60+1:03d}. {question} "
                "Tôi vẫn còn hóa đơn và bao bì. Xin trả lời ngắn gọn, cho biết thời hạn, "
                "giấy tờ cần chuẩn bị và bước tiếp theo. Tôi muốn biết liệu mình cần tới cửa hàng hay có thể gửi hàng từ nhà. Nếu cần ảnh, cho biết nên chụp phần nào.")
        suffixes.append(fit(text, "<|im_end|>\n<|im_start|>assistant\n",128))
        # Change the early store ID in the system message, preserving the token count.
        starts.append(enc(f"{i:03d}"))
    assert len(set(map(tuple,starts))) == COUNT
    assert len({tuple(s[:BLOCK]) for s in suffixes}) == COUNT
    data = dict(model=MODEL,revision=REV,prefix=prefix,suffixes=suffixes,starts=starts,
                policy=tok.decode(prefix,skip_special_tokens=False),
                example=tok.decode(suffixes[0],skip_special_tokens=False))
    FIXTURE.write_text(json.dumps(data, ensure_ascii=False,indent=None)+'\n',encoding='utf8')

def prompts(shared=True):
    d=json.loads(FIXTURE.read_text(encoding='utf8'))
    assert (d['model'],d['revision']) == (MODEL,REV)
    for s,x in zip(d['suffixes'], d['starts']):
        p=d['prefix']+s
        if not shared:
            p[5:8]=x
        assert len(p)==4224
        yield p

def fingerprint():
    return hashlib.sha256(FIXTURE.read_bytes()).hexdigest()

if __name__ == '__main__':
    import sys
    build(sys.argv[1])
    print(fingerprint())
