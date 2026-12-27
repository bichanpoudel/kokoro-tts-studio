"""Run with: uv run python -m unittest discover tests

These check the logic around the speech engine; no model is loaded or downloaded.
"""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

_tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
_start = os.getcwd()
os.chdir(_tmp.name)  # tts.app makes its outputs folder where it is started
from tts import app as tts  # noqa: E402
from tts import subtitles  # noqa: E402

os.chdir(_start)
ID = "20260101_120000_abc123"


class Text(unittest.TestCase):
    def test_sentences_are_not_cut_at_decimals_or_web_addresses(self):
        self.assertEqual(tts.split_text("It costs 3.14 at example.com today."), ["It costs 3.14 at example.com today."])

    def test_no_words_are_lost(self):
        text = '...and then? "Yes!" she said. Version 2.0 costs $1.50 (really). No end'
        self.assertEqual(" ".join(tts.split_text(text)), text)
        long = " ".join(f"Sentence number {i} is here." for i in range(200))
        chunks = tts.split_text(long)
        self.assertEqual(" ".join(chunks), long)
        self.assertTrue(all(len(c) <= tts.MAX_CHUNK_CHARS and c.endswith(".") for c in chunks))

    def test_blocks_keep_every_word(self):
        text = "\n\n".join(" ".join(f"Line {i} of part {p}." for i in range(40)) for p in range(3))
        blocks = tts.split_into_blocks(text, 50)
        self.assertEqual(" ".join(blocks).split(), text.split())
        self.assertTrue(all(len(b.split()) <= 50 for b in blocks))

    def test_names_are_safe(self):
        self.assertEqual(tts.safe_name("../a:b?.txt"), "ab.txt")
        self.assertEqual(tts.safe_name("part_two"), "part two")
        self.assertEqual(tts.safe_name("talk.original"), "talk original")
        self.assertEqual(tts.safe_name("CON"), "_CON")
        self.assertTrue(tts.safe_name("???").startswith("audio_"))


class Jobs(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(self.dir.cleanup)
        tts.set_output_dir(Path(self.dir.name))
        self.addCleanup(tts.jobs.clear)
        self.engine = tts.engine
        self.addCleanup(setattr, tts, "engine", self.engine)

    def make(self, **options):
        class Fake:
            ready = True

            def synthesize(self, text, voice, speed):
                return np.zeros(2400, dtype=np.float32)

        tts.engine = Fake()
        job = tts.create_job(["One. Two.", "", "Three."], pause=0.5, **options)
        tts.process(job)
        return job

    def test_a_job_makes_audio_and_history(self):
        job = self.make(name="demo", mp3=True, keep_parts=False)
        self.assertEqual(job["status"], "done", job["error"])
        self.assertEqual(sorted(p.name for p in (Path(self.dir.name) / job["id"]).iterdir()),
                         ["demo.mp3", "demo.txt", "demo.wav", "job.json"])
        self.assertAlmostEqual(tts.sf.info(Path(self.dir.name) / job["id"] / "demo.wav").duration, 0.7, places=3)
        self.assertEqual([h["name"] for h in tts.list_history()], ["demo"])

    def test_freeing_space_keeps_the_recording(self):
        job = self.make(name="demo", keep_parts=True)
        folder = Path(self.dir.name) / job["id"]
        # a recording made before such names were changed
        (folder / "demo.wav").rename(folder / "part_01x.wav")
        (folder / "demo.original.wav").write_bytes(b"x")
        data = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        data["files"]["wav"] = f"{job['id']}/part_01x.wav"
        (folder / "job.json").write_text(json.dumps(data), encoding="utf-8")
        self.assertGreater(tts.free_space(), 0)
        self.assertEqual([p.name for p in folder.glob("*.wav")], ["part_01x.wav"])

    def test_a_damaged_history_entry_does_not_hide_the_others(self):
        self.make(name="good")
        (Path(self.dir.name) / ID).mkdir()
        (Path(self.dir.name) / ID / "job.json").write_text('{"id": "2026')
        self.assertEqual([h["name"] for h in tts.list_history()], ["good"])


class Server(unittest.TestCase):
    def setUp(self):
        self.web = tts.app.test_client()

    def test_only_this_computer(self):
        self.assertEqual(self.web.get("/api/history").status_code, 200)
        self.assertEqual(self.web.get("/api/history", headers={"Host": "127.0.0.1:5000"}).status_code, 200)
        self.assertEqual(self.web.get("/api/history", headers={"Host": "evil.example"}).status_code, 403)
        split = {"data": '{"text": "Hi."}', "content_type": "text/plain"}
        self.assertEqual(self.web.post("/api/split", **split, headers={"Origin": "https://evil.example"}).status_code, 403)
        self.assertEqual(self.web.post("/api/split", **split, headers={"Origin": "http://localhost"}).status_code, 200)

    def test_bad_requests(self):
        for body in ([], {}, {"blocks": "text"}, {"blocks": [1]}, {"blocks": [""]}, {"blocks": ["Hi."], "voice": "x"}):
            self.assertEqual(self.web.post("/api/generate", json=body).status_code, 400, body)
        self.assertEqual(self.web.delete(f"/api/history/{ID}%0A").status_code, 404)
        self.assertEqual(self.web.get("/audio/..%2f..%2fsecret.txt").status_code, 404)


class Subtitles(unittest.TestCase):
    def test_words_come_from_the_text_and_times_from_the_audio(self):
        heard = [subtitles.Word(w, i, i + 0.9) for i, w in enumerate(["Kale", "Varan", "waited."])]
        words, fixed = subtitles.fix_words(heard, "Kael Varen waited.")
        self.assertEqual([w.text for w in words], ["Kael", "Varen", "waited."])
        self.assertEqual((words[0].start, words[-1].end, fixed), (0, 2.9, 2))

    def test_subtitles_never_overlap(self):
        words = [subtitles.Word(f"word{i}" + ("." if i % 9 == 8 else ""), i * 0.3, i * 0.3 + 0.28) for i in range(100)]
        cues = subtitles.make_cues(words)
        self.assertEqual(" ".join(c.text for c in cues).split(), [w.text for w in words])
        self.assertTrue(all(a.end <= b.start for a, b in zip(cues, cues[1:])))
        self.assertTrue(all(len(line) <= subtitles.MAX_LINE for c in cues for line in c.text.split("\n")))

    def test_time_format(self):
        self.assertEqual(subtitles.srt_time(3661.5), "01:01:01,500")


if __name__ == "__main__":
    unittest.main()
