from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from contact_check import AreaIndex, CheckedSession
from evidence_thread import EvidenceThread, identity, resolve_clip
from request_journal import signature
from test_contact_check import checked
from test_region_session import sample, FIND, SAME, PREV, DURATION


class Places(unittest.TestCase):
    def make(self, v=None, policy='mean'):
        v = v or sample()
        reader = CheckedSession(AreaIndex([v]), [checked(v)], policy=policy)
        return EvidenceThread(reader)

    def test_change_target_and_keep_place(self):
        record = self.make()
        start = record.ask(FIND)
        second = record.ask(SAME)
        self.assertNotEqual(start['observation']['prediction'], second['observation']['prediction'])
        self.assertEqual(start['place'], second['place'])
        self.assertEqual(second['observation']['relation'], 'B')
        self.assertNotEqual(start['observation']['anchor'], second['observation']['anchor'])
        start['place'] = 'moved'
        self.assertEqual(record.transcript()['history'][0]['place'], second['place'])
        d = record.ask(DURATION)
        self.assertEqual(d['place'], second['place'])
        self.assertIsNone(d['observation'])
        self.assertFalse(d['answer']['continuity_verified'])
        prev = record.ask(PREV)
        self.assertEqual(prev['before'], d['place'])
        self.assertNotEqual(prev['place'], d['place'])
        self.assertEqual(prev['observation']['relation'], 'phone')

    def test_not_ear_only(self):
        reader = self.make()
        start = reader.ask(FIND)
        row = reader.ask('这次有没有摸耳朵？')
        self.assertEqual(row['answer']['status'], 'unsupported_request')
        self.assertEqual(row['place'], start['place'])
        self.assertIsNone(row['observation'])
        with self.assertRaises(ValueError):
            reader.ask(None)

    def test_no_match_no_marker_no_clip(self):
        s = self.make(policy='both')
        row = s.ask(FIND)
        self.assertIsNone(row['place'])
        self.assertIsNone(row['observation'])
        self.assertEqual(row['answer']['status'], 'review_required')
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)/'bundle'
            s.export(tmp,d)
            self.assertEqual([p.name for p in d.iterdir()], ['conversation.json'])
            self.assertTrue(s.verify(d))
            with self.assertRaises(ValueError):
                s.export(tmp,d)
            (d/'conversation.json').write_text('{}')
            with self.assertRaises(ValueError):
                s.verify(d)

    def test_place_sensitive_to_original_clock(self):
        v = sample()
        r = self.make(v)
        one = r.ask(FIND)
        other = self.make(replace(v, reel=replace(v.reel,offset=v.reel.offset+1)))
        self.assertNotEqual(one['place'], other.ask(FIND)['place'])
        with self.assertRaises(ValueError):
            identity(None)

    def test_top_tie_not_an_automatic_choice(self):
        s = self.make(sample(tie=True))
        self.assertEqual(s.ask(FIND)['answer']['status'],'review_required')
        self.assertIsNone(s.ask(DURATION)['place'])

    def test_wrong_place_and_edited_clock(self):
        r = self.make()
        r.ask(FIND)
        p = r.reader.current
        ticks = list(range(8,8+12*12,4))
        obj = dict(video='a.mp4', frames=len(ticks), proposal=p.as_dict(),
                   original_pts=ticks,review={'before':{'frame':p.points[0]*3}})
        doc = dict(review=obj, checksum=signature(obj))
        self.assertEqual(resolve_clip(p,doc)['seconds'], 8.)
        r.ask(SAME)
        self.assertEqual(resolve_clip(r.reader.current,doc)['seconds'], 7.)
        r.ask(PREV)
        with self.assertRaises(ValueError):
            resolve_clip(r.reader.current,doc)
        ticks[24]+=1
        with self.assertRaises(ValueError):
            resolve_clip(p,doc)
        doc['checksum']=signature(obj)
        with self.assertRaises(ValueError):
            resolve_clip(p,doc)

    def test_interleaving_and_failed_delivery(self):
        r = self.make()
        r.ask(FIND)
        with self.assertRaises(ValueError):
            EvidenceThread(r.reader)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)/'session'
            with self.assertRaises(FileNotFoundError):
                r.export(tmp,folder)
            self.assertFalse(folder.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])
        r.reader.ask(SAME)
        with self.assertRaises(ValueError):
            r.ask(DURATION)


if __name__ == '__main__':
    unittest.main()
