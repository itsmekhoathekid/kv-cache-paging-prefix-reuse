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

class PairedWorkload(unittest.TestCase):
    def test_counterbalanced_slices(self):
        # Reconstruct IDs actually sent after tagging each load level.
        for n in [4, 32, 63]:
            seen = set()
            for ci in [0,1]:
                for shared in [True, False]:
                    start=ci*(n+1)
                    batch=list(prompts(shared))[start:start+n+1]
                    for p in batch:
                        p[5]=[17,15,18,16][2*ci+int(shared)]
                    keys={tuple(p[:BLOCK]) for p in batch}
                    self.assertEqual(len(keys),1 if shared else n+1)
                    self.assertFalse(keys & seen)
                    seen.update(keys)

    def test_apc_is_only_engine_difference(self):
        self.assertEqual(b.arguments(False)[:-1], b.arguments(True)[:-1])
        self.assertEqual(b.arguments(False)[-1], '--no-enable-prefix-caching')
        self.assertEqual(b.arguments(True)[-1], '--enable-prefix-caching')

    def test_docker_command_dry_run(self):
        # Check launch arguments without starting Docker or claiming a GPU.
        import tempfile
        from pathlib import Path
        with tempfile.TemporaryDirectory() as d, patch('socket.socket') as sock, \
                patch.object(b.sp,'Popen') as proc, patch.object(b,'wait_server'):
            sock.return_value.__enter__.return_value.connect_ex.return_value = 1
            for on in [False, True]:
                with b.engine('docker',on,Path(d)/'server.log'):
                    cmd = proc.call_args.args[0]
                    self.assertEqual(cmd[cmd.index(b.IMAGE)+1:], b.arguments(on)+['--host','0.0.0.0'])
                    self.assertIn('127.0.0.1:8765:8765',cmd)
                    self.assertIn('device=0',cmd)
