"""One-to-one source-reference screening and label-isolated candidate arrays.

This is data preparation, not semantic certification, model training, source
group validation or a train/fit/test split. Raw files are never changed.
"""
import argparse
import csv
import hashlib
import hmac
import json
import secrets
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .review_tasks import annotation_signature, digest, write_csv, write_json, write_jsonl


def jsonl(path):return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line]


def inspect_reference(row, policy):
    """Return a source-reference proposal and explicit unresolved rule reasons."""
    reasons=[];label='';basis='DIRECTORY_XML_REFERENCE_CONSISTENCY'
    if row['quality_status']!='READABLE':reasons.append('UNREADABLE_IMAGE')
    if row['frames']!=1 or row['dtype']!='uint16' or row['samples_per_pixel']!=1:
        reasons.append('IMAGE_FORMAT_REVIEW')
    if row['pixel_min']==row['pixel_max']:reasons.append('CONSTANT_IMAGE')
    if row['population_claim'] in policy['good_population_claims']:
        label=policy['good_reference_label'];basis=policy['good_reference_basis']
        if row.get('defect_labels'):reasons.append('GOOD_WITH_XML_DEFECT_CLAIM')
    elif row['population_claim']=='DEFECT_DIRECTORY_CLAIM':
        labels=set(row['defect_labels'])
        if row['xml_status']!='PARSED':reasons.append('XML_MISSING_OR_UNPARSED')
        if len(labels)>1:reasons.append('MULTIPLE_RAW_DEFECT_TYPES')
        elif not labels:reasons.append('NO_DEFECT_TYPE_IN_XML')
        else:
            label=next(iter(labels))
            if label in policy['heterogeneous_collection_labels']:reasons.append('OTHER_COLLECTION_UNDEFINED_TYPE')
            elif label not in policy['allowed_defect_labels']:reasons.append('TYPE_OUTSIDE_NAMED_CANDIDATES')
        if row['directory_class'] not in labels or not row['directory_class']:
            reasons.append('DIRECTORY_XML_REFERENCE_DIFFERENCE')
        if row['filename_match'] not in {'EXACT','TIFF_EXTENSION_ONLY'}:reasons.append('XML_IDENTITY_REVIEW')
        if row['dimension_match'] is not True:reasons.append('XML_SIZE_REVIEW')
        if row['boxes_invalid_actual'] or row['boxes_invalid_xml'] or 'OBJECT_ERROR' in row['issues']:
            reasons.append('COORDINATE_OR_OBJECT_REVIEW')
        if 'XML_DEPTH_MISMATCH' in row['issues']:reasons.append('XML_DEPTH_REVIEW')
    else:reasons.append('UNKNOWN_POPULATION_NO_NORMAL_INFERENCE')
    return label,basis,sorted(set(reasons))


def screen(rows, xml_records, policy, key):
    by_xml={x['xml_path']:x for x in xml_records};groups=defaultdict(list)
    for row in rows:groups[row['pixel_sha256'] or 'unreadable:'+row['image_id']].append(row)
    ledger=[];content=[]
    for pixel_hash,members in sorted(groups.items()):
        members=sorted(members,key=lambda r:r['image_id'])
        ident='s_'+hmac.new(key,pixel_hash.encode(),hashlib.sha256).hexdigest()[:32]
        claims=[inspect_reference(r,policy) for r in members]
        labels={c[0] for c in claims};reasons=set(reason for c in claims for reason in c[2])
        if len(labels)!=1:reasons.add('PIXEL_GROUP_REFERENCE_DISAGREEMENT')
        if len({tuple(r['defect_labels']) for r in members})>1:
            reasons.add('PIXEL_GROUP_XML_TYPE_SET_DIFFERENCE')
        eligible=not reasons and bool(claims[0][0])
        signatures={digest(annotation_signature(by_xml[r['xml_path']]['objects']))
                    if r['xml_path'] else digest(None) for r in members}
        reference_label=claims[0][0] if len(labels)==1 else ''
        group={'sample_id':ident,'pixel_sha256':pixel_hash,'eligible_candidate':eligible,
               'reference_label':reference_label,'member_count':len(members),
               'member_image_ids':[r['image_id'] for r in members],
               'representative_path':members[0]['image_path'],
               'representative_image_id':members[0]['image_id'],'dhash':members[0]['dhash'],
               'unresolved_reasons':sorted(reasons),
               'xml_variant_difference':len(signatures)>1,
               'region_analysis_status':'PENDING_COORDINATE_AND_SEMANTIC_REVIEW',
               'source_group_status':'UNVERIFIED','semantic_status':'NOT_INDEPENDENTLY_CERTIFIED'}
        content.append(group)
        for row,(own_label,basis,own_reasons) in zip(members,claims):
            ledger.append({'image_id':row['image_id'],'image_path':row['image_path'],'xml_path':row['xml_path'],
                'sample_id':ident,'pixel_sha256':pixel_hash,'directory_class':row['directory_class'],
                'raw_xml_defect_labels':row['defect_labels'],'proposed_source_reference':own_label,
                'reference_basis':basis,'candidate_reference':reference_label if eligible else '',
                'screening_status':'CANDIDATE_BY_SOURCE_RULE' if eligible else 'HOLD_FOR_REVIEW',
                'own_reasons':own_reasons,'group_reasons':sorted(reasons),
                'original_audit_issues':row['issues'],'semantic_visual_review':'NOT_PERFORMED_BY_SCREENING_CODE',
                'reference_source_is_researcher_definition':basis==policy['good_reference_basis'],
                'source_partition':row['supplied_partition']})
    if len({g['sample_id'] for g in content})!=len(content):raise ValueError('Opaque ID collision')
    return ledger,content


def reference_comparisons(content, policy):
    """Perceptual similarity retrieves examples; it never changes eligibility."""
    anchors=[g for g in content if g['eligible_candidate'] and g['dhash']]
    hashes=np.array([int(g['dhash'],16) for g in anchors],dtype=np.uint64)
    byte_bits=np.array([n.bit_count() for n in range(256)],dtype=np.uint8)
    labels=sorted({g['reference_label'] for g in anchors})
    per_label={label:np.array([i for i,g in enumerate(anchors) if g['reference_label']==label]) for label in labels}
    output=[]
    for g in content:
        if g['eligible_candidate']:continue
        suggestions=[]
        if g['dhash'] and anchors:
            xor=np.bitwise_xor(hashes,np.uint64(int(g['dhash'],16)))
            distances=byte_bits[xor.view(np.uint8).reshape(-1,8)].sum(axis=1)
            for label,indices in per_label.items():
                index=int(indices[np.argmin(distances[indices])]);ref=anchors[index]
                suggestions.append({'reference_sample_id':ref['sample_id'],
                    'reference_source_label':label,'reference_image_path':ref['representative_path'],
                    'hamming_distance_0_to_64':int(distances[index])})
            suggestions.sort(key=lambda s:(s['hamming_distance_0_to_64'],s['reference_sample_id']))
        output.append({'query_sample_id':g['sample_id'],'query_image_ids':g['member_image_ids'],
            'query_image_path':g['representative_path'],'unresolved_reasons':g['unresolved_reasons'],
            'comparison_examples':suggestions[:policy['assistance']['number_of_reference_labels']],
            'method':'RECORDED_DHASH_EXAMPLE_RETRIEVAL','semantic_verdict':'NOT_PRODUCED',
            'visual_review_status':'NOT_VISUALLY_REVIEWED_BY_THIS_RETRIEVAL',
            'interpretation':'Similarity examples are not type probabilities, diagnoses or automatic corrections'})
    return output


def build(audit, root, policy_path, out, model_view, workers=4):
    audit,root,policy_path,out,model_view=[Path(p).resolve() for p in (audit,root,policy_path,out,model_view)]
    if any(p==root or root in p.parents or p==audit or audit in p.parents for p in [out,model_view]):
        raise ValueError('New outputs must be outside source data and the source audit')
    if out==model_view or out in model_view.parents or model_view in out.parents:
        raise ValueError('Private reference records and model arrays need separate directories')
    for p in [out,model_view]:
        if p.exists() and any(p.iterdir()):raise ValueError('Use new or empty output directories')
    audit_summary=json.loads((audit/'summary.json').read_text())
    if Path(audit_summary['dataset_root']).resolve()!=root:raise ValueError('Audit/source root mismatch')
    policy=json.loads(policy_path.read_text());rows=jsonl(audit/'images.jsonl');xs=jsonl(audit/'xml_records.jsonl')
    key=secrets.token_bytes(32);ledger,groups=screen(rows,xs,policy,key)
    candidates=[g for g in groups if g['eligible_candidate']]
    by_id={r['image_id']:r for r in rows}
    out.mkdir(parents=True,exist_ok=True);vault=out/'private_reference';vault.mkdir()
    model_view.mkdir(parents=True,exist_ok=True);(model_view/'arrays').mkdir()
    write_json(out/'build_state.json',{'status':'BUILDING','training_started':False})
    write_json(vault/'opaque_id_key.local.json',{'hmac_key_hex':key.hex()})
    write_jsonl(vault/'all_images.jsonl',ledger);write_jsonl(vault/'content_groups.jsonl',groups)
    write_csv(vault/'全量逐图核对.csv',ledger,list(ledger[0]) if ledger else ['image_id'])
    held=[r for r in ledger if r['screening_status']=='HOLD_FOR_REVIEW']
    write_csv(vault/'待核图像.csv',held,list(ledger[0]) if ledger else ['image_id'])
    write_csv(vault/'候选原图及参考标签.csv',[r for r in ledger if r['screening_status']=='CANDIDATE_BY_SOURCE_RULE'],list(ledger[0]) if ledger else ['image_id'])
    write_csv(vault/'隔离参考标签.csv',[{'sample_id':g['sample_id'],'reference_label':g['reference_label'],
        'member_image_ids':g['member_image_ids'],'representative_path':g['representative_path'],
        'source_group_status':g['source_group_status'],'semantic_status':g['semantic_status']} for g in candidates],
        ['sample_id','reference_label','member_image_ids','representative_path','source_group_status','semantic_status'])
    comparisons=reference_comparisons(groups,policy)
    write_jsonl(vault/'assisted_comparisons.jsonl',comparisons)
    write_csv(vault/'待核对照案例.csv',comparisons,['query_sample_id','query_image_ids','query_image_path',
        'unresolved_reasons','comparison_examples','method','semantic_verdict','visual_review_status','interpretation'])
    comparison_by_id={r['query_sample_id']:r for r in comparisons}
    assistance=[{'image_id':r['image_id'],'image_path':r['image_path'],'query_sample_id':r['sample_id'],
        'comparison_examples':comparison_by_id[r['sample_id']]['comparison_examples'],
        'semantic_verdict':'UNRESOLVED','reviewer':'','review_date':'','decision':'','evidence_reference':''} for r in held]
    write_csv(vault/'逐图辅助复核填报.csv',assistance,['image_id','image_path','query_sample_id','comparison_examples',
        'semantic_verdict','reviewer','review_date','decision','evidence_reference'])

    def export(g):
        row=by_id[g['representative_image_id']];source=root/row['image_path']
        raw=source.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=row['file_sha256']:raise ValueError('Source changed since audit')
        with Image.open(source) as image:
            image.load();array=np.asarray(image)
        ph=hashlib.sha256();ph.update(json.dumps([0,array.shape,array.dtype.str],separators=(',',':')).encode());ph.update(array.tobytes(order='C'))
        if ph.hexdigest()!=g['pixel_sha256']:raise ValueError('Decoded pixels differ from audited source')
        filename='arrays/'+g['sample_id']+'.npy'
        np.save(model_view/filename,array,allow_pickle=False)
        return {'sample_id':g['sample_id'],'array_file':filename}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        manifest=[]
        for i,record in enumerate(pool.map(export,candidates),1):
            manifest.append(record)
            if i%3000==0 or i==len(candidates):print(f'lossless masked arrays {i}/{len(candidates)}',flush=True)
    manifest.sort(key=lambda r:r['sample_id'])
    with (model_view/'samples.csv').open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['sample_id','array_file']);writer.writeheader();writer.writerows(manifest)
    groups_by_id={g['sample_id']:g for g in groups};rounds=[];included=set()
    for name,selected in [('USER_GOOD_REFERENCE',[g for g in candidates if g['reference_label']==policy['good_reference_label']]),
                          ('NAMED_DIRECTORY_XML_REFERENCE',[g for g in candidates if g['reference_label']!=policy['good_reference_label']])]:
        included.update(g['sample_id'] for g in selected)
        rounds.append({'round':name,'new_pixel_groups':len(selected),'cumulative_pixel_groups':len(included),
            'cumulative_original_files':sum(groups_by_id[i]['member_count'] for i in included),
            'remaining_original_files':len(rows)-sum(groups_by_id[i]['member_count'] for i in included)})
    write_json(out/'rounds.json',rounds)
    inputs=[audit/'images.jsonl',audit/'xml_records.jsonl',audit/'summary.json',policy_path]
    summary={'version':'screening-0.6','completed_utc':datetime.now(timezone.utc).isoformat(),
        'source_image_files':len(rows),'source_xml_files':len(xs),'source_pixel_groups':len(groups),
        'candidate_original_files':len(rows)-len(held),'candidate_pixel_groups':len(candidates),
        'held_original_files':len(held),'held_pixel_groups':len(groups)-len(candidates),
        'candidate_class_pixel_counts':dict(Counter(g['reference_label'] for g in candidates)),
        'candidate_class_file_counts':dict(Counter(r['candidate_reference'] for r in ledger if r['screening_status']=='CANDIDATE_BY_SOURCE_RULE')),
        'held_file_reason_counts':dict(Counter(reason for r in held for reason in r['group_reasons'])),
        'held_groups_with_reference_examples':sum(bool(c['comparison_examples']) for c in comparisons),
        'assistance_semantics':'Example retrieval only; no automatic reclassification or visual certification',
        'all_files_have_one_ledger_row':len(ledger)==len(rows)==len({r['image_id'] for r in ledger}),
        'expert_certifications_created':0,'training_started':False,'split_created':False,
        'model_view':str(model_view),'private_reference_directory':str(vault),
        'model_manifest_sha256':hashlib.sha256((model_view/'samples.csv').read_bytes()).hexdigest(),
        'model_manifest_fields':['sample_id','array_file'],'source_pixels_modified':False,
        'image_burned_in_marks_removed':False,'independent_visual_review_of_all_images':False,
        'source_independence':'UNVERIFIED','pool_status':'UNPARTITIONED_SOURCE_REFERENCE_CANDIDATE_CACHE',
        'input_sha256':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        'builder_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'rounds':rounds}
    write_json(out/'summary.json',summary);write_json(out/'build_state.json',{'status':'CANDIDATE_BUILD_COMPLETE_AWAITING_INDEPENDENT_VERIFICATION','training_started':False})
    return summary


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--audit',required=True);p.add_argument('--root',required=True)
    p.add_argument('--policy',default='config/selection_policy.v0.6.draft.json')
    p.add_argument('--out',required=True);p.add_argument('--model-view',required=True);p.add_argument('--workers',type=int,default=4)
    a=p.parse_args();print(json.dumps(build(a.audit,a.root,a.policy,a.out,a.model_view,a.workers),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
