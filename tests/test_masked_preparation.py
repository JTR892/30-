"""Synthetic screening and label isolation checks; no NDT certification."""
import copy
import csv
import hashlib
import json
import tempfile
import unittest
import importlib.util
from pathlib import Path

import numpy as np
from PIL import Image

from weldstudy.masked_data import MaskedArrayDataset
from weldstudy.prepare import build, reference_comparisons, screen
from weldstudy.xml_audit import run_audit


class MaskedPreparationTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.base=Path(self.tmp.name);self.raw=self.base/'raw';self.raw.mkdir()
        self.audit=self.base/'audit';self.out=self.base/'private';self.model=self.base/'model'
        self.policy={'allowed_defect_labels':['气孔','裂纹'],'heterogeneous_collection_labels':['其它缺陷'],
            'auxiliary_labels':['焊缝'],'good_population_claims':['NORMAL_RESEARCHER_CONFIRMED'],
            'good_reference_label':'无缺陷','good_reference_basis':'RESEARCHER_OPERATIONAL_DEFINITION_2026_11_29',
            'assistance':{'number_of_reference_labels':3}}
        self.policy_path=self.base/'policy.json';self.policy_path.write_text(json.dumps(self.policy))
        self.config={'population_roots':{'bad':'DEFECT_DIRECTORY_CLAIM','good':'NORMAL_RESEARCHER_CONFIRMED'},
            'directory_classes':{'pores':'气孔','cracks':'裂纹','other':'其它缺陷'},'partition_names':['train','test'],
            'known_defect_labels':['气孔','裂纹','其它缺陷'],'auxiliary_labels':['焊缝'],'heterogeneous_labels':['其它缺陷']}
        self.config_path=self.base/'audit-config.json';self.config_path.write_text(json.dumps(self.config))

    def add(self,path,seed,label=None,box=(1,1,4,5)):
        p=self.raw/path;p.parent.mkdir(parents=True,exist_ok=True)
        array=np.random.default_rng(seed).integers(0,65535,(10,12),dtype=np.uint16)
        Image.fromarray(array).save(p,tiffinfo={270:'PRIVATE SOURCE NAME AND LABEL'})
        if label:
            p.with_suffix('.xml').write_text(f'<annotation><folder>{label}</folder><filename>{p.name}</filename>'
                '<size><width>12</width><height>10</height><depth>1</depth></size>'
                f'<object><name>{label}</name><bndbox><xmin>{box[0]}</xmin><ymin>{box[1]}</ymin>'
                f'<xmax>{box[2]}</xmax><ymax>{box[3]}</ymax></bndbox></object></annotation>')
        return array

    def inputs(self):
        rows=[json.loads(l) for l in (self.audit/'images.jsonl').read_text().splitlines()]
        xs=[json.loads(l) for l in (self.audit/'xml_records.jsonl').read_text().splitlines()]
        return rows,xs

    def test_good_source_rule_and_duplicate_conflict_preserve_one_to_one(self):
        self.add('good/g.tif',1);self.add('bad/train/pores/a.tif',2,'气孔')
        self.add('bad/test/cracks/b.tif',2,'裂纹');self.add('unmapped/u.tif',3)
        run_audit(self.raw,self.audit,self.config_path,1)
        ledger,groups=screen(*self.inputs(),self.policy,b'fixed synthetic key')
        self.assertEqual(len(ledger),4)
        self.assertEqual(sum(g['eligible_candidate'] for g in groups),1)
        good=next(r for r in ledger if r['image_path'].startswith('good/'))
        self.assertEqual(good['candidate_reference'],'无缺陷')
        self.assertTrue(good['reference_source_is_researcher_definition'])
        unknown=next(r for r in ledger if r['image_path'].startswith('unmapped/'))
        self.assertIn('UNKNOWN_POPULATION_NO_NORMAL_INFERENCE',unknown['own_reasons'])
        duplicate=next(g for g in groups if g['member_count']==2)
        self.assertFalse(duplicate['eligible_candidate']);self.assertIn('PIXEL_GROUP_REFERENCE_DISAGREEMENT',duplicate['unresolved_reasons'])

    def test_valid_box_variants_do_not_select_an_xml_as_truth(self):
        self.add('bad/train/pores/a.tif',4,'气孔');self.add('bad/test/pores/b.tif',4,'气孔',(2,1,4,5))
        run_audit(self.raw,self.audit,self.config_path,1)
        ledger,groups=screen(*self.inputs(),self.policy,b'fixed synthetic key')
        self.assertEqual(len(groups),1);self.assertTrue(groups[0]['eligible_candidate'])
        self.assertTrue(groups[0]['xml_variant_difference']);self.assertEqual(len(ledger),2)
        self.assertEqual(groups[0]['region_analysis_status'],'PENDING_COORDINATE_AND_SEMANTIC_REVIEW')

    def test_other_and_unknown_comparisons_never_relabel_candidates(self):
        self.add('bad/train/pores/a.tif',5,'气孔');self.add('bad/train/other/b.tif',6,'其它缺陷')
        run_audit(self.raw,self.audit,self.config_path,1)
        _,groups=screen(*self.inputs(),self.policy,b'fixed synthetic key');before=copy.deepcopy(groups)
        result=reference_comparisons(groups,self.policy)
        self.assertEqual(groups,before);self.assertEqual(len(result),1)
        self.assertEqual(result[0]['semantic_verdict'],'NOT_PRODUCED')
        self.assertEqual(result[0]['comparison_examples'][0]['reference_source_label'],'气孔')
        self.assertIn('OTHER_COLLECTION_UNDEFINED_TYPE',result[0]['unresolved_reasons'])
        for g in groups:g['eligible_candidate']=False
        self.assertEqual(len(reference_comparisons(groups,self.policy)),2)

    def test_model_arrays_equal_raw_pixels_and_have_no_source_metadata_or_targets(self):
        original=self.add('good/private-original-class.tif',7)
        with Image.open(self.raw/'good/private-original-class.tif') as source:
            self.assertIn('PRIVATE SOURCE',source.tag_v2[270])
        run_audit(self.raw,self.audit,self.config_path,1)
        before={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in self.raw.rglob('*') if p.is_file()}
        result=build(self.audit,self.raw,self.policy_path,self.out,self.model,1)
        self.assertEqual(result['candidate_pixel_groups'],1)
        data=MaskedArrayDataset(self.model);self.assertEqual(len(data),1);self.assertTrue(np.array_equal(data[0],original))
        self.assertEqual(data[0].dtype,np.uint16)
        manifest=(self.model/'samples.csv').read_text()
        self.assertEqual(manifest.splitlines()[0],'sample_id,array_file')
        for forbidden in ['good','无缺陷','气孔','private-original-class','PRIVATE SOURCE']:
            self.assertNotIn(forbidden,manifest)
        self.assertTrue(all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==sha for p,sha in before.items()))
        with self.assertRaises(ValueError):build(self.audit,self.raw,self.policy_path,self.out,self.model,1)

    def test_model_reader_rejects_label_column_and_source_links(self):
        self.add('good/g.tif',8);run_audit(self.raw,self.audit,self.config_path,1)
        build(self.audit,self.raw,self.policy_path,self.out,self.model,1)
        manifest=self.model/'samples.csv';original=manifest.read_text()
        manifest.write_text(original.replace('sample_id,array_file','sample_id,array_file,label'))
        with self.assertRaises(ValueError):MaskedArrayDataset(self.model)
        manifest.write_text(original)
        array=next((self.model/'arrays').glob('*.npy'));external=self.base/'external.npy'
        array.rename(external);array.symlink_to(external)
        with self.assertRaises(ValueError):MaskedArrayDataset(self.model)

    def test_independent_verifier_detects_pixels_and_inventory_changes(self):
        self.add('good/g.tif',9);self.add('bad/train/other/o.tif',10,'其它缺陷')
        run_audit(self.raw,self.audit,self.config_path,1)
        build(self.audit,self.raw,self.policy_path,self.out,self.model,1)
        path=Path(__file__).resolve().parents[1]/'scripts/verify_prepared_pool.py'
        spec=importlib.util.spec_from_file_location('independent_pool_check',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        result=module.verify(self.raw,self.audit,self.out,self.model,self.policy_path,1)
        self.assertTrue(result['passed'],result['errors'])
        array=next((self.model/'arrays').glob('*.npy'));np.save(array,np.zeros((10,12),dtype=np.uint16))
        result=module.verify(self.raw,self.audit,self.out,self.model,self.policy_path,1)
        self.assertFalse(result['passed']);self.assertTrue(any('MODEL_PIXELS_CHANGED' in str(e) for e in result['errors']))
        self.add('good/added-after-audit.tif',11)
        result=module.verify(self.raw,self.audit,self.out,self.model,self.policy_path,1)
        self.assertFalse(result['passed']);self.assertIn(['SOURCE_IMAGE_INVENTORY_DIFFERENCE'],result['errors'])


if __name__=='__main__':unittest.main()
