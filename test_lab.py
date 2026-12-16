import unittest, io, json
from unittest.mock import patch
import benchmark as b
from simulate import snapshot
from workload import prompts, BLOCK

class Lab(unittest.TestCase):
    def test_blocks(self):
        for n,w in [(16,0),(17,15),(31,1),(32,0)]:
            self.assertEqual(list(snapshot([n]))[1]['unused'],w)
        self.assertEqual(list(snapshot([4224]*4))[1]['kv_mib'],462)
        with self.assertRaises(ValueError):list(snapshot([9000]))

    def test_prompts(self):
        common,control=list(prompts()),list(prompts(False))
        self.assertEqual(len({tuple(p[:4096]) for p in common}),1)
        self.assertEqual(len({tuple(p[:BLOCK]) for p in control}),len(control))
        self.assertEqual(len({tuple(p[4096:4112]) for p in common}),len(common))
        for a,c in zip(common,control):
            self.assertEqual(a[8:],c[8:])

    def test_metrics(self):
        self.assertEqual(b.parse_metrics('vllm:prefix_cache_hits_total{engine="0"} 2e3')['prefix_cache_hits_total'],2000)
        self.assertEqual(b.percentile(list(range(1,101)),.95),95)

    def test_local_stream(self):
        # Small wire-format fixture. No network and no GPU result.
        body=b'data: {"choices":[{"text":""}]}\n\ndata: {"choices":[{"text":"yes"}]}\n\ndata: {"choices":[],"usage":{"prompt_tokens":2,"completion_tokens":32}}\n\ndata: [DONE]\n'
        with patch.object(b.http,'urlopen',return_value=io.BytesIO(body)),patch.object(b,'CLOCK',side_effect=[1,1.25,2]):
            self.assertEqual(b.complete([1,2])['ttft_ms'],250)
