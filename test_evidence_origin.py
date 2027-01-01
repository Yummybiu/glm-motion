from dataclasses import replace
from copy import deepcopy
from importlib.util import find_spec
from pathlib import Path
from unittest import TestCase,skipUnless
import json
import tempfile
import numpy as np

import evidence_origin as eo
import motion_index as mi
from episode_video import Archive,write_archive
from motion_events import Reel
from request_journal import signature,dumps
import wrist_index as wi
import test_wrist_index as demo
import test_motion_index as samples


@skipUnless(find_spec('av') and find_spec('cv2') and find_spec('torch'),'local vision packages required')
class OriginTests(TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root=Path(tmp.name)
        self.movie,db,self.views=samples.LocalFiles().fixture(self.root,irregular=True)
        self.archive=Archive(db)
        outfile=self.root/'scores.reel.json'
        wi.build(self.views,outfile,demo.Layout.Reader(),batch=4)
        self.reel=Reel.load(json.loads(outfile.read_bytes()))
        self.file=outfile.with_suffix('.audit')
        self.audit=json.loads(self.file.read_bytes())

    def bind(self,*args):
        return eo.bind(self.reel,self.archive,self.views,args[0] if args else self.file)

    def test_roundtrip(self):
        b=self.bind()
        self.assertEqual(b.crops,len(self.reel.rows)*2)
        self.assertEqual(eo.Binding.load(b.body(),b.fingerprint),b)
        self.assertEqual(b,self.bind(self.audit))
        b.require(self.reel,self.archive)

    def test_same_source_clock_different_person(self):
        b=self.bind()
        rows=[]
        for r in self.archive.rows:
            sides={int(i):(hand,next(self.archive.pixels([hand['rgb']])))for i,hand in r['hands'].items()}
            rows.append((r['frame'],r['pts'],r['tick'],sides))
        info=deepcopy(self.archive.info)
        info['pose']['click']=[.7,.45]
        other=self.root/'other.sqlite'
        write_archive(other,info,rows)
        a=Archive(other)
        self.assertEqual(a.info['source'],self.reel.source)
        self.assertEqual(a.rows,self.archive.rows)
        with self.assertRaises(ValueError):
            b.require(self.reel,a)
        with self.assertRaises(ValueError):
            eo.bind(self.reel,a,self.views,self.audit)

    def test_rebase_session(self):
        r=self.reel
        moved=replace(r,first=101,offset=34*r.clock,rows=tuple(replace(x,frame=x.frame+101)for x in r.rows))
        b=eo.bind(moved,self.archive,self.views,self.file)
        b.require(moved,self.archive)
        with self.assertRaises(ValueError):
            b.require(r,self.archive)
        with self.assertRaises(ValueError):
            eo.bind(replace(moved,video='other.mp4'),self.archive,self.views,self.file)

    def test_pictures_even_if_manifest_was_rewritten(self):
        meta,pic=mi.read_views(self.views)
        pic[0,:112,224:]=0
        meta['pixels']=mi._sha(pic.tobytes())
        np.savez(self.views,views=pic,meta=dumps(meta),checksum=signature(meta))
        self.audit['input']=signature(meta)
        with self.assertRaisesRegex(ValueError,'pixels'):
            self.bind(self.audit)

    def test_cost(self):
        for k in ('crops','encoded_visual_tokens','decoder_rows','batch'):
            audit=deepcopy(self.audit)
            audit['cost'][k]+=1
            with self.assertRaises(ValueError):
                self.bind(audit)

    def test_wrong_score(self):
        a=deepcopy(self.audit)
        a['votes']['phone'][0]=[demo.hand(-5),demo.hand(-3)]
        with self.assertRaises(ValueError):
            self.bind(a)

    def test_wrong_evidence(self):
        b=self.bind()
        for k in ('checksum','input','revision','producer'):
            with self.assertRaises(ValueError):
                self.bind(dict(self.audit,**{k:'d'*64}))
        for x in (dict(b.body(),reader='new'),dict(b.body(),schema='other'),[],None):
            with self.assertRaises(ValueError):
                eo.Binding.load(x,b.fingerprint)
        with self.assertRaises(ValueError):
            eo.Binding.load(b.body(),'8'*64)

    def test_changed_location(self):
        b=self.bind()
        v=list(self.reel.rows)
        v[-1]=replace(v[-1],held=-1)
        r=replace(self.reel,rows=tuple(v))
        with self.assertRaises(ValueError):
            b.require(r,self.archive)
        with self.assertRaises(ValueError):
            eo.bind(r,self.archive,self.views,self.file)

    def test_modified_grid(self):
        b=self.bind()
        self.archive.rows[0]['hands']['0']['box'][0]+=1
        with self.assertRaises(ValueError):
            b.require(self.reel,self.archive)
