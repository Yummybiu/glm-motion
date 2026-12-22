"""Synthetic geometry checks. These tests contain no sport recordings or labels."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from track_review import COLUMNS, geometric_view, load, render
from mark_tracks import Marks


def row(t="1",shot="S8",person="P73",key="rw",x=".35",y=".65"):
    return dict(zip(COLUMNS,[t,shot,person,key,x,y]))


class TrackTests(unittest.TestCase):
    def test_save_continue_undo_and_split(self):
        with TemporaryDirectory() as d:
            out=Path(d)/"scratch.csv"
            times=[0.,.04,.09]
            a=Marks(times,out)
            a.point(0,76,"rw",(.6,.2))
            a.point(0,76,"rw",(.7,.4))
            a.undo()
            a.cut(1)
            a.point(2,76,"center",(.3,.1))
            b=Marks(times,out)
            self.assertEqual(b.points,a.points)
            self.assertEqual(b.cuts,{0,1})
            self.assertEqual(b.points[0][("P76","rw")],(.6,.2))
            self.assertEqual(load(out)[1]["p"],{})
            b.point(2,76,"lw",(.7,.5))
            self.assertEqual(load(out)[2]["p"]["S2P1"]["lw"],[.7,.5])
            with self.assertRaises(ValueError):
                Marks([0.,.04],out)
            with self.assertRaises(ValueError):
                b.point(0,7,"ls",(2,.7))

    def test_blank_undo_not_a_replay(self):
        with TemporaryDirectory() as d:
            out=Path(d)/"scratch.csv"
            a=Marks([0.,1.],out)
            a.point(0,1,"net_l",(.6,.2))
            a.undo()
            self.assertFalse(any(Marks([0.,1.],out).points))
            with self.assertRaises(ValueError):
                load(out)

    def test_resets_and_gaps(self):
        f=geometric_view([row(),row(person="P22",key="ls"),
                          row("1.04",person="frame",key="tick",x="",y=""),
                          row("1.08",person="P22",key="rs"),
                          row("2.1","S4","P22","lw")])
        self.assertEqual(f[1]["p"],{})
        self.assertEqual(f[2]["p"],{"S1P2":{"rs":[.35,.65]}})
        self.assertEqual(f[3]["p"],{"S2P1":{"lw":[.35,.65]}})

    def test_no_extra_metadata(self):
        h=render([row(),row(person="ball",key="center"),row(person="court",key="net_l")])
        self.assertNotIn("P73",h)
        self.assertNotIn("__OBSERVATIONS__",h)
        self.assertIn("S1P1",h)
        self.assertIn("default-src 'none'",h)
        self.assertIn('"ball":{"center":[0.35,0.65]}',h)
        with self.assertRaises(ValueError):
            render([{**row(),"role":"spiker"}])
        with self.assertRaises(ValueError):
            render([row(person="spiker")])

    def test_invalid(self):
        for rows in ([],[row(x="nan")],[row(t="inf")],[row(x="1.1")],[row(key="role")],
                     [row(),row()],[row(),row(t=".5")],[row(),row(shot="S2")],
                     [row(),row("2","S2"),row("3","S8")],
                     [row(person="frame",key="tick",x="",y="")]):
            with self.subTest(rows=rows),self.assertRaises(ValueError):
                geometric_view(rows)

    def test_read_csv(self):
        with TemporaryDirectory() as d:
            file=Path(d)/"test.csv"
            file.write_text("t,shot,id,key,x,y\n0,S2,P1,rw,0,1\n",encoding="utf-8-sig")
            self.assertEqual(load(file)[0]["p"]["S1P1"]["rw"],[0,1])
            file.write_text("t,shot,id,key,x,y,answer\n0,S2,P1,rw,0,1,false\n",encoding="utf-8")
            with self.assertRaises(ValueError):
                load(file)


if __name__=="__main__":
    unittest.main()
