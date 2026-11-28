"""Independent source/XML, eligibility and opaque-array verification.

This curator-side program may read private reference labels. It is not imported
by the model-facing reader and never trains or changes reference labels.
"""
import argparse
import csv
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path, PureWindowsPath
from xml.dom import minidom

import numpy as np


def jsonl(p):return [json.loads(line) for line in p.read_text().splitlines() if line]


def text(node,key):
    nodes=node.getElementsByTagName(key)
    return ''.join(n.data for n in nodes[0].childNodes if n.nodeType==n.TEXT_NODE).strip() if nodes else ''


def verify(root,audit,screen,model,policy_path,workers=4):
    root,audit,screen,model,policy_path=[Path(p).resolve() for p in (root,audit,screen,model,policy_path)]
    summary=json.loads((screen/'summary.json').read_text());policy=json.loads(policy_path.read_text())
    rows=jsonl(audit/'images.jsonl');vault=screen/'private_reference'
    ledger=jsonl(vault/'all_images.jsonl');groups=jsonl(vault/'content_groups.jsonl')
    errors=[];actual={};expected=defaultdict(list)
    for filename,wanted in summary['input_sha256'].items():
        if hashlib.sha256(Path(filename).read_bytes()).hexdigest()!=wanted:errors.append(['INPUT_CHANGED',filename])
    image_paths={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.suffix.lower() in {'.tif','.tiff','.png','.jpg','.jpeg','.bmp'}}
    xml_paths={str(p.relative_to(root)) for p in root.rglob('*') if p.is_file() and p.suffix.lower()=='.xml'}
    if image_paths!={r['image_path'] for r in rows}:errors.append(['SOURCE_IMAGE_INVENTORY_DIFFERENCE'])
    if xml_paths!={r['xml_path'] for r in jsonl(audit/'xml_records.jsonl')}:errors.append(['SOURCE_XML_INVENTORY_DIFFERENCE'])
    def source_check(r):
        h=hashlib.sha256();p=root/r['image_path']
        with p.open('rb') as f:
            for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
        bad=[];label='';xml_labels=set();valid=True
        if h.hexdigest()!=r['file_sha256']:bad.append('IMAGE_BYTES_CHANGED')
        labels=set();filename='';size_ok=False;coords_ok=True
        if r['xml_path']:
            raw=(root/r['xml_path']).read_bytes()
            if hashlib.sha256(raw).hexdigest()!=r['xml_sha256']:bad.append('XML_BYTES_CHANGED')
            probe=raw.replace(b'\x00',b'').upper()
            if b'<!DOCTYPE' in probe or b'<!ENTITY' in probe:raise ValueError('Unexpected XML declaration')
            doc=minidom.parseString(raw);filename=text(doc,'filename')
            size=doc.getElementsByTagName('size')[0]
            size_ok=int(text(size,'width'))==r['width'] and int(text(size,'height'))==r['height'] and int(text(size,'depth'))==r['samples_per_pixel']
            for obj in doc.getElementsByTagName('object'):
                labels.add(text(obj,'name'))
                try:
                    x1,y1,x2,y2=[float(text(obj,k)) for k in ['xmin','ymin','xmax','ymax']]
                    coords_ok &= all(math.isfinite(v) for v in [x1,y1,x2,y2]) and 0<=x1<x2<=r['width'] and 0<=y1<y2<=r['height']
                except (ValueError,TypeError):coords_ok=False
            doc.unlink();xml_labels=labels-set(policy['auxiliary_labels'])
            if sorted(xml_labels)!=r['defect_labels']:bad.append('RAW_XML_LABEL_DIFFERENCE')
        if not(r['quality_status']=='READABLE' and r['frames']==1 and r['dtype']=='uint16' and r['samples_per_pixel']==1 and r['pixel_min']!=r['pixel_max']):valid=False
        if r['population_claim'] in policy['good_population_claims']:
            label=policy['good_reference_label'];valid &= not xml_labels
        elif r['population_claim']=='DEFECT_DIRECTORY_CLAIM':
            label=next(iter(xml_labels)) if len(xml_labels)==1 else ''
            actual_name=Path(r['image_path']).name;recorded=PureWindowsPath(filename).name
            a,b=Path(actual_name),Path(recorded)
            identity_ok=actual_name==recorded or (bool(recorded) and a.stem==b.stem and a.suffix.lower() in {'.tif','.tiff'} and b.suffix.lower() in {'.tif','.tiff'})
            valid &= bool(label) and label in policy['allowed_defect_labels'] and label==r['directory_class'] and size_ok and coords_ok and identity_ok
        else:valid=False
        return r,{'label':label,'xml_labels':tuple(sorted(xml_labels)),'valid':bool(valid)},bad
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(r,claim,bad) in enumerate(pool.map(source_check,rows),1):
            if bad:errors.append([r['image_id'],bad])
            actual[r['image_id']]=claim;expected[r['pixel_sha256'] or 'unreadable:'+r['image_id']].append(r)
            if i%4000==0 or i==len(rows):print('source/XML independently checked',i,'/',len(rows),flush=True)
    expected_candidates=set();labels={}
    for ph,members in expected.items():
        claims=[actual[r['image_id']] for r in members]
        if all(c['valid'] for c in claims) and len({c['label'] for c in claims})==1 and len({c['xml_labels'] for c in claims})==1:
            expected_candidates.add(ph);labels[ph]=claims[0]['label']
    by_source={r['image_id']:r for r in rows};by_group={g['sample_id']:g for g in groups}
    if len(by_source)!=len(rows) or len({r['image_id'] for r in ledger})!=len(ledger) or len(ledger)!=len(rows):errors.append(['ONE_TO_ONE_COVERAGE_FAILURE'])
    if {r['image_id'] for r in ledger}!=set(by_source):errors.append(['SOURCE_ID_SET_DIFFERENCE'])
    actual_candidates={g['pixel_sha256'] for g in groups if g['eligible_candidate']}
    if actual_candidates!=expected_candidates:errors.append(['CANDIDATE_GROUP_SET_DIFFERENCE'])
    for r in ledger:
        source=by_source[r['image_id']];eligible=source['pixel_sha256'] in expected_candidates
        if (r['screening_status']=='CANDIDATE_BY_SOURCE_RULE')!=eligible:errors.append(['WRONG_SOURCE_BUCKET',r['image_id']])
        if r['candidate_reference']!=(labels[source['pixel_sha256']] if eligible else ''):errors.append(['WRONG_REFERENCE',r['image_id']])
        if r['image_path']!=source['image_path'] or r['xml_path']!=source['xml_path']:errors.append(['SOURCE_LINK_DIFFERENCE',r['image_id']])
        if r['raw_xml_defect_labels']!=list(actual[r['image_id']]['xml_labels']):errors.append(['LEDGER_XML_LABEL_DIFFERENCE',r['image_id']])
        group=by_group[r['sample_id']]
        if group['pixel_sha256']!=source['pixel_sha256'] or r['image_id'] not in group['member_image_ids']:errors.append(['GROUP_LINK_DIFFERENCE',r['image_id']])
        if r['semantic_visual_review']!='NOT_PERFORMED_BY_SCREENING_CODE':errors.append(['UNSUPPORTED_VISUAL_REVIEW_CLAIM'])
    for g in groups:
        members=expected[g['pixel_sha256']]
        if set(g['member_image_ids'])!={r['image_id'] for r in members} or g['member_count']!=len(members):errors.append(['DUPLICATE_MEMBER_LOST',g['sample_id']])
    with (model/'samples.csv').open(encoding='utf-8',newline='') as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;manifest=list(reader)
    if fields!=['sample_id','array_file']:errors.append(['MODEL_MANIFEST_HAS_NONWHITELIST_FIELDS'])
    expected_ids={g['sample_id'] for g in groups if g['eligible_candidate']}
    if len(manifest)!=len(expected_ids) or {r['sample_id'] for r in manifest}!=expected_ids:errors.append(['MODEL_SAMPLE_SET_DIFFERENCE'])
    physical_files={str(p.relative_to(model)) for p in model.rglob('*') if p.is_file()}
    if physical_files!={'samples.csv'}|{r['array_file'] for r in manifest}:errors.append(['EXTRA_OR_MISSING_MODEL_FILES'])
    def array_check(r):
        p=model/r['array_file'];bad=[];ident=r['sample_id']
        if not re.fullmatch(r's_[0-9a-f]{32}',ident) or r['array_file']!='arrays/'+ident+'.npy':bad.append('NONOPAQUE_MODEL_PATH')
        if p.is_symlink() or p.parent.is_symlink() or not p.resolve().is_relative_to(model):bad.append('SOURCE_LINK_IN_MODEL_VIEW')
        array=np.load(p,allow_pickle=False)
        if array.ndim!=2 or array.dtype!=np.uint16:bad.append('UNEXPECTED_ARRAY_FORMAT')
        h=hashlib.sha256();h.update(json.dumps([0,array.shape,array.dtype.str],separators=(',',':')).encode());h.update(array.tobytes(order='C'))
        if h.hexdigest()!=by_group[ident]['pixel_sha256']:bad.append('MODEL_PIXELS_CHANGED')
        return ident,bad
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i,(ident,bad) in enumerate(pool.map(array_check,manifest),1):
            if bad:errors.append([ident,bad])
            if i%4000==0 or i==len(manifest):print('model arrays independently checked',i,'/',len(manifest),flush=True)
    examples=jsonl(vault/'assisted_comparisons.jsonl');held_ids=set(by_group)-expected_ids
    if len(examples)!=len(held_ids) or {r['query_sample_id'] for r in examples}!=held_ids:errors.append(['HELD_GROUP_ASSISTANCE_COVERAGE_FAILURE'])
    for record in examples:
        query=by_group[record['query_sample_id']]
        if record['semantic_verdict']!='NOT_PRODUCED':errors.append(['UNSUPPORTED_RETRIEVAL_DIAGNOSIS'])
        ref_labels=[]
        for ref in record['comparison_examples']:
            anchor=by_group[ref['reference_sample_id']];ref_labels.append(ref['reference_source_label'])
            if not anchor['eligible_candidate'] or anchor['reference_label']!=ref['reference_source_label']:errors.append(['WRONG_ASSISTANCE_REFERENCE'])
            distance=(int(query['dhash'],16)^int(anchor['dhash'],16)).bit_count()
            if distance!=ref['hamming_distance_0_to_64']:errors.append(['WRONG_RECORDED_HASH_DISTANCE'])
        if len(ref_labels)!=len(set(ref_labels)):errors.append(['DUPLICATED_REFERENCE_LABEL_EXAMPLES'])
    for filename in ['全量逐图核对.csv','候选原图及参考标签.csv','待核图像.csv']:
        with (vault/filename).open(encoding='utf-8-sig',newline='') as f:exported=list(csv.DictReader(f))
        desired=ledger if filename=='全量逐图核对.csv' else [r for r in ledger if (r['screening_status']=='CANDIDATE_BY_SOURCE_RULE')==(filename=='候选原图及参考标签.csv')]
        if len(exported)!=len(desired) or {r['image_id'] for r in exported}!={r['image_id'] for r in desired}:errors.append(['CSV_SOURCE_SET_DIFFERENCE',filename])
    candidate_files=sum(len(expected[h]) for h in expected_candidates)
    if summary['candidate_pixel_groups']!=len(expected_candidates) or summary['candidate_original_files']!=candidate_files:errors.append(['SUMMARY_COUNT_DIFFERENCE'])
    result={'passed':not errors,'verified_utc':datetime.now(timezone.utc).isoformat(),
        'source_images_rehashed':len(rows),'source_xml_rehashed_and_minidom_parsed':sum(bool(r['xml_path']) for r in rows),
        'all_source_ledger_rows_checked':len(ledger),'expected_candidate_pixel_groups':len(expected_candidates),
        'expected_candidate_original_files':candidate_files,'expected_held_original_files':len(rows)-candidate_files,
        'model_arrays_redecoded_and_pixel_hashed':len(manifest),'model_manifest_fields':fields,
        'held_group_assistance_records_checked':len(examples),'missing_candidate_groups':len(expected_candidates-actual_candidates),
        'unjustified_candidate_groups':len(actual_candidates-expected_candidates),
        'semantic_certifications_created':0,'training_started':False,
        'scope':'Independent source/XML rule coverage and explicit label-field/path/metadata isolation; not all-image visual diagnosis or source independence',
        'verifier_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'errors':errors}
    (screen/'independent_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',required=True);p.add_argument('--audit',required=True);p.add_argument('--screen',required=True)
    p.add_argument('--model-view',required=True);p.add_argument('--policy',default='config/selection_policy.v0.6.draft.json');p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();result=verify(a.root,a.audit,a.screen,a.model_view,a.policy,a.workers)
    print(json.dumps(result,ensure_ascii=False,indent=2));raise SystemExit(0 if result['passed'] else 2)
