#!/usr/bin/env python3
"""
eds/extract_scr_eds.py — ré-extraction des créatinines plasmatiques de la cohorte SOS AORTE
dans l'EDS de l'HEGP (Oracle i2b2, CDWEGP), avec le module d'appariement de Louis et Ivan
(`Work/EDS HEGP/ID_MAP.py`, fonction `i2b2_idmap`).

Étapes
  1. identifiants du registre : `ipp` de base.xlsx + `IPP_redcap` / `NIP` de NIP_lookup.xlsx ;
  2. appariement : IPP → NIP (`type_x='IPP-NIP'`), puis NIP → patient_num (`type_x='NIP'`),
     et `FUSIONS` pour les identités fusionnées ; tableau d'appariement par année de chirurgie ;
  3. découverte des concepts « créatinine » dans CONCEPT_DIMENSION (à valider à l'écran) ;
  4. extraction d'OBSERVATION_FACT par paquets de patient_num, fenêtre −365 j / +90 j autour de d_bloc ;
  5. écriture de final_sCr_v2.csv au format de final_sCr.csv (+ concept_label, tval_char, location_cd),
     eds_concepts_creatinine.csv, eds_mapping_report.csv, eds_README.md. Rien de nominatif n'est imprimé.

À lancer sur le Mac, dans l'environnement de `Work/EDS HEGP` (.venv : oracledb, pandas, requests) :
    export I2B2_USER='…' I2B2_PWD='…' I2B2_MAP_USER='…' I2B2_MAP_PASS='…'
    python3 eds/extract_scr_eds.py --schema I2B2DATA --dry-run      # étapes 1–3 seulement
    python3 eds/extract_scr_eds.py --schema I2B2DATA                 # extraction complète
Les mots de passe ne sont jamais écrits dans ce fichier ni dans les sorties.
"""
import argparse
import os
import sys
from datetime import date, datetime

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
PIPELINE = os.path.dirname(HERE)
PA_DIR = os.path.dirname(PIPELINE)                       # …/AKI_AORTA/PICTURE AORTA
EDS_DIR = os.path.join(os.path.dirname(os.path.dirname(PA_DIR)), 'EDS HEGP')   # …/Work/EDS HEGP
sys.path.insert(0, EDS_DIR)

KNOWN_SCR_CODES = ['BIO:20104', 'BIO:16153', 'BIO:1006']           # codes déjà utilisés par s0_pa.py
SUSPECT_CODES = ['BIO:5849', 'BIO:14791', 'BIO:14793', 'BIO:14796', 'BIO:14799', 'BIO:1104', 'BIO:26918']
CHUNK = 900                                                         # limite Oracle : 1 000 valeurs par IN


def connect():
    import oracledb
    lib = os.path.join(EDS_DIR, 'IC')
    if os.path.isdir(lib):
        oracledb.init_oracle_client(lib_dir=lib)
    user, pwd = os.environ.get('I2B2_USER'), os.environ.get('I2B2_PWD')
    if not user or not pwd:
        sys.exit("Définir I2B2_USER et I2B2_PWD dans l'environnement (jamais dans le code).")
    dsn = oracledb.makedsn(os.environ.get('I2B2_HOST', 'egp-sdlatran2.egp.aphp.fr'),
                           int(os.environ.get('I2B2_PORT', '1521')), os.environ.get('I2B2_SID', 'CDWEGP'))
    return oracledb.connect(user=user, password=pwd, dsn=dsn)


def registry_ids():
    """Identifiants du registre, sans aucune donnée nominative."""
    base = pd.read_excel(os.path.join(PA_DIR, 'base.xlsx'))
    lk = pd.read_excel(os.path.join(PA_DIR, 'NIP_lookup.xlsx'))[['IPP_redcap', 'NIP', 'DANS_I2B2']]
    ids = pd.DataFrame({'ipp': base['ipp'].astype(str).str.strip()})
    ids['d_bloc'] = pd.to_datetime(base.get('d_bloc'), errors='coerce')
    ids['year'] = ids['d_bloc'].dt.year
    lk['ipp'] = lk['IPP_redcap'].astype(str).str.strip()
    lk['NIP_hosp'] = pd.to_numeric(lk['NIP'], errors='coerce').astype('Int64').astype(str)
    ids = ids.merge(lk[['ipp', 'NIP_hosp', 'DANS_I2B2']], on='ipp', how='left').drop_duplicates('ipp')
    return ids


def map_identities(ids, conn, user, pwd):
    from ID_MAP import i2b2_idmap
    # 1. IPP → NIP (les IPP REDCap, anciens ou nouveaux formats)
    m1 = i2b2_idmap(pd.DataFrame({'IPP': ids['ipp']}), type_x='IPP-NIP', tag='PA_ipp2nip',
                    connection=conn, user=user, password=pwd)
    ipp2nip = m1.dropna(subset=['y']).drop_duplicates('x').set_index('x')['y'].astype(str)
    ids['NIP_from_ipp'] = ids['ipp'].map(ipp2nip)
    # 2. tous les NIP candidats : issus de l'IPP, de NIP_lookup, et l'IPP lui-même (il peut déjà être un NIP)
    cand = pd.unique(pd.concat([ids['NIP_from_ipp'], ids['NIP_hosp'], ids['ipp']]).dropna().astype(str))
    cand = [c for c in cand if c not in ('<NA>', 'nan', '')]
    m2 = i2b2_idmap(pd.DataFrame({'NIP': cand}), type_x='NIP', tag='PA_nip2pnum',
                    connection=conn, user=user, password=pwd)
    nip2pn = m2.dropna(subset=['y']).drop_duplicates('x').set_index('x')['y'].astype(str)
    # 3. identités fusionnées (un NIP ancien absorbé par un autre)
    try:
        m3 = i2b2_idmap(pd.DataFrame({'NIP': cand}), type_x='FUSIONS', tag='PA_fusions',
                        connection=conn, user=user, password=pwd)
        fus = m3.dropna(subset=['y']).drop_duplicates('x').set_index('x')['y'].astype(str)
    except Exception as e:                                    # le service peut refuser ce type
        print(f"  FUSIONS non disponible ({type(e).__name__}) : étape ignorée")
        fus = pd.Series(dtype=str)

    def resolve(row):
        for key, src in ((row['ipp'], 'ipp'), (row['NIP_from_ipp'], 'ipp→nip'), (row['NIP_hosp'], 'nip_lookup')):
            if pd.isna(key) or key in ('<NA>', 'nan'):
                continue
            if key in nip2pn.index:
                return nip2pn[key], src
            if key in fus.index and fus[key] in nip2pn.index:
                return nip2pn[fus[key]], src + '+fusion'
        return None, 'unmatched'
    res = ids.apply(resolve, axis=1, result_type='expand')
    ids['patient_num'], ids['match_src'] = res[0], res[1]
    return ids


def discover_concepts(conn, schema):
    q = f"""SELECT concept_cd, name_char, concept_path FROM {schema}.CONCEPT_DIMENSION
            WHERE UPPER(name_char) LIKE '%CREAT%'"""
    c = pd.read_sql(q, con=conn)
    c.columns = [x.lower() for x in c.columns]
    up = c['name_char'].str.upper()
    c['urinary'] = up.str.contains('URIN|CLAIR|CLEAR|/24|DEBIT', regex=True)
    c['known'] = c['concept_cd'].isin(KNOWN_SCR_CODES)
    c['suspect'] = c['concept_cd'].isin(SUSPECT_CODES)
    return c.sort_values(['urinary', 'known', 'concept_cd'], ascending=[True, False, True])


def concept_usage(conn, schema, codes):
    q = f"""SELECT concept_cd, COUNT(*) AS n, MIN(start_date) AS first_use, MAX(start_date) AS last_use,
                   MIN(units_cd) AS unit_example
            FROM {schema}.OBSERVATION_FACT WHERE concept_cd IN ({','.join("'" + x + "'" for x in codes)})
            GROUP BY concept_cd"""
    u = pd.read_sql(q, con=conn)
    u.columns = [x.lower() for x in u.columns]
    return u


def extract(conn, schema, pnums, codes, d0, d1):
    cols = 'patient_num, encounter_num, concept_cd, start_date, nval_num, tval_char, units_cd, location_cd'
    out = []
    code_list = ','.join("'" + x + "'" for x in codes)
    for i in range(0, len(pnums), CHUNK):
        chunk = pnums[i:i + CHUNK]
        q = f"""SELECT {cols} FROM {schema}.OBSERVATION_FACT
                WHERE patient_num IN ({','.join(str(int(p)) for p in chunk)})
                  AND concept_cd IN ({code_list})
                  AND start_date BETWEEN TO_DATE('{d0}', 'YYYY-MM-DD') AND TO_DATE('{d1}', 'YYYY-MM-DD')"""
        part = pd.read_sql(q, con=conn)
        part.columns = [x.lower() for x in part.columns]
        out.append(part)
        print(f"  paquet {i // CHUNK + 1}/{(len(pnums) - 1) // CHUNK + 1} : {len(part):,} lignes")
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--schema', default=os.environ.get('I2B2_SCHEMA', 'I2B2DATA'),
                    help="propriétaire des tables OBSERVATION_FACT / CONCEPT_DIMENSION (voir --list-schemas)")
    ap.add_argument('--list-schemas', action='store_true', help="imprime les propriétaires des tables i2b2 et sort")
    ap.add_argument('--dry-run', action='store_true', help="appariement + concepts, sans extraction")
    ap.add_argument('--codes', default='', help="codes concept retenus, séparés par des virgules (défaut : connus + validés)")
    ap.add_argument('--before', type=int, default=365)
    ap.add_argument('--after', type=int, default=90)
    args = ap.parse_args()

    conn = connect()
    if args.list_schemas:
        t = pd.read_sql("""SELECT owner, table_name FROM all_tables
                           WHERE table_name IN ('OBSERVATION_FACT','CONCEPT_DIMENSION','PATIENT_DIMENSION','VISIT_DIMENSION')
                           ORDER BY owner, table_name""", con=conn)
        print(t.to_string(index=False))
        return
    map_user = os.environ.get('I2B2_MAP_USER') or os.environ.get('I2B2_USER', '').split('[')[0]
    map_pwd = os.environ.get('I2B2_MAP_PASS')
    if not map_pwd:
        sys.exit("Définir I2B2_MAP_PASS (mot de passe du service id_map).")

    print("1. Identifiants du registre")
    ids = registry_ids()
    print(f"   {len(ids)} patients, {ids['NIP_hosp'].notna().sum()} avec un NIP dans NIP_lookup")

    print("2. Appariement IPP → NIP → patient_num")
    ids = map_identities(ids, conn, map_user, map_pwd)
    rep = ids.groupby('year', dropna=False).agg(patients=('ipp', 'size'),
                                                matched=('patient_num', lambda s: int(s.notna().sum())))
    rep['via'] = ids.groupby('year', dropna=False)['match_src'].agg(lambda s: dict(s.value_counts()))
    rep.loc['Total'] = [len(ids), int(ids['patient_num'].notna().sum()), dict(ids['match_src'].value_counts())]
    print(rep.to_string())
    rep.to_csv(os.path.join(HERE, 'eds_mapping_report.csv'))
    ids[['ipp', 'patient_num', 'match_src']].to_csv(os.path.join(HERE, 'eds_ipp_to_patient_num.csv'), index=False)

    print("3. Concepts « créatinine » dans CONCEPT_DIMENSION")
    concepts = discover_concepts(conn, args.schema)
    usage = concept_usage(conn, args.schema, concepts['concept_cd'].tolist())
    concepts = concepts.merge(usage, on='concept_cd', how='left')
    concepts.to_csv(os.path.join(HERE, 'eds_concepts_creatinine.csv'), index=False)
    print(concepts[['concept_cd', 'name_char', 'urinary', 'known', 'suspect', 'n', 'first_use', 'last_use', 'unit_example']]
          .to_string(index=False))
    if args.dry_run:
        print("Dry run : valider la liste des concepts (eds_concepts_creatinine.csv), puis relancer avec --codes.")
        return

    codes = [c.strip() for c in args.codes.split(',') if c.strip()] or \
        concepts.loc[~concepts['urinary'], 'concept_cd'].tolist()
    pn = ids.dropna(subset=['patient_num'])
    d0 = (ids['d_bloc'].min() - pd.Timedelta(days=args.before)).strftime('%Y-%m-%d')
    d1 = (ids['d_bloc'].max() + pd.Timedelta(days=args.after)).strftime('%Y-%m-%d')
    print(f"4. Extraction : {len(pn)} patients, {len(codes)} concepts, {d0} → {d1}")
    obs = extract(conn, args.schema, pn['patient_num'].astype(int).unique().tolist(), codes, d0, d1)

    print("5. Écriture")
    pn2ipp = pn.drop_duplicates('patient_num').set_index(pn['patient_num'].astype(int))['ipp']
    obs['NIP'] = obs['patient_num'].astype(int).map(pn2ipp)          # = identifiant REDCap, clé du pipeline
    obs = obs.merge(concepts[['concept_cd', 'name_char']].rename(columns={'name_char': 'concept_label'}),
                    on='concept_cd', how='left')
    # fenêtre par patient : −before / +after autour de d_bloc
    dbloc = ids.set_index('ipp')['d_bloc']
    obs['start_date'] = pd.to_datetime(obs['start_date'])
    rel = (obs['start_date'] - obs['NIP'].map(dbloc)).dt.days
    obs = obs[rel.between(-args.before, args.after) | rel.isna()]
    out = obs.rename(columns={'patient_num': 'patient_enc', 'encounter_num': 'encounter_enc'})[
        ['patient_enc', 'encounter_enc', 'concept_cd', 'start_date', 'nval_num', 'units_cd', 'NIP',
         'concept_label', 'tval_char', 'location_cd']]
    path = os.path.join(PA_DIR, 'final_sCr_v2.csv')
    out.to_csv(path)
    cov = out.groupby('NIP').size()
    byyear = ids.assign(has_scr=ids['ipp'].isin(cov.index)).groupby('year', dropna=False)['has_scr'].agg(['size', 'sum'])
    with open(os.path.join(HERE, 'eds_README.md'), 'w') as f:
        f.write(f"# Extraction EDS HEGP — créatinines SOS AORTE\n\nDate : {datetime.now():%Y-%m-%d %H:%M} ; schéma {args.schema} ; "
                f"concepts : {', '.join(codes)} ; fenêtre −{args.before}/+{args.after} j autour de d_bloc.\n\n"
                f"Patients du registre {len(ids)} ; appariés {int(ids['patient_num'].notna().sum())} ; "
                f"avec ≥ 1 créatinine {len(cov)} ; lignes {len(out):,}.\n\n"
                f"Couverture par année de chirurgie (patients, avec créatinine) :\n\n{byyear.to_string()}\n")
    print(f"   {path} : {len(out):,} lignes, {len(cov)} patients avec ≥ 1 créatinine")
    print(byyear.to_string())
    conn.close()


if __name__ == '__main__':
    main()
