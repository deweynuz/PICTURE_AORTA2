# PICTURE AORTA — Ré-extraction des créatinines plasmatiques via l'EDS de l'HEGP (i2b2)

Rédigé le 5 novembre 2026. Deux parties : (1) le constat et le cahier des charges de l'extraction, à transmettre à l'équipe EDS ou à exécuter soi-même ; (2) un prompt prêt à coller dans une session Claude qui aurait accès à l'EDS (ou qui aide à écrire la requête).

## 1. Constat : l'extraction actuelle (`final_sCr.csv`) ne couvre que les patients opérés depuis 2018

Calcul du 5 novembre 2026 (base SOS AORTE `base.xlsx`, 1 034 patients avec pathologie aortique aiguë opérée ; `final_sCr.csv` ; `NIP_lookup.xlsx`) :

| Année de chirurgie | Opérés | Inclus (≥ 2 créatinines post-op) | Avec ≥ 1 créatinine i2b2 | `DANS_I2B2` = vrai |
|---|---|---|---|---|
| 2010 | 31 | 4 | 2 | 2 |
| 2011 | 43 | 9 | 8 | 8 |
| 2012 | 55 | 7 | 2 | 2 |
| 2013 | 83 | 14 | 6 | 6 |
| 2014 | 86 | 12 | 9 | 9 |
| 2015 | 85 | 12 | 5 | 5 |
| 2016 | 81 | 15 | 6 | 6 |
| 2017 | 68 | 42 | 7 | 7 |
| 2018 | 76 | 68 | 28 | 28 |
| 2019 | 62 | 60 | 60 | 60 |
| 2020 | 75 | 67 | 72 | 72 |
| 2021 | 93 | 84 | 88 | 88 |
| 2022 | 58 | 54 | 52 | 52 |
| 2023 | 66 | 62 | 64 | 64 |
| 2024 | 61 | 58 | 57 | 57 |
| 2025 | 5 | 5 | 5 | 5 |

Lecture : avant 2018, moins de 10 % des opérés ont une créatinine dans l'extrait i2b2 ; à partir de 2019, la quasi-totalité. Les 455 patients exclus pour « < 2 créatinines post-opératoires » sont à 431 sur 455 des patients absents de l'extrait (`DANS_I2B2` = faux), presque tous opérés entre 2010 et 2017 ; 16 seulement ont des créatinines REDCap (J0, J1, J2, J7) mais pas i2b2. L'entrepôt lui-même contient des valeurs de 2000 à 2026 : ce n'est pas la profondeur de l'EDS qui manque, c'est l'appariement des patients. Les identifiants REDCap (`ipp`) existent sous deux formats (ancien NIP à 10 chiffres commençant par 10…, nouvel IPP commençant par 80…) ; les patients anciens n'ont vraisemblablement pas été retrouvés par IPP lors de la première extraction.

Conséquence pour l'article 1 : la cohorte de dérivation est amputée de 44 % de ses opérés, concentrés sur 2010–2017, ce qui sera lu comme un biais de sélection temporel. Une ré-extraction complète est la seule correction propre.

## 2. Cahier des charges de l'extraction

**Population.** Les 2 166 patients du registre SOS AORTE (pas seulement les opérés, pour ne pas refaire la demande pour les prochains travaux). Clés d'appariement à fournir toutes : `ipp` REDCap (ancien ou nouveau format), `NIP` hospitalier de `NIP_lookup.xlsx`, et, pour les patients non retrouvés par identifiant, nom, nom de naissance, prénom, date de naissance, sexe et date d'admission (colonnes `NOM`, `NOM2`, `PRENOM`, `DDN`, `SEXE`, `DATE_ADMISSION` du même fichier). Demander explicitement le taux d'appariement par année de chirurgie et la liste des patients non appariés.

**Concepts biologiques.** Créatinine plasmatique ou sérique, toutes méthodes et tous laboratoires : les codes déjà rencontrés sont `BIO:20104`, `BIO:16153`, `BIO:1006` (les trois utilisés par le pipeline), et l'extrait contenait aussi `BIO:5849`, `BIO:14791`, `BIO:14793`, `BIO:14796`, `BIO:14799`, `BIO:1104`, `BIO:26918` à faire vérifier (gaz du sang ? créatinine sur automate délocalisé ?). Demander la liste de tous les concepts dont le libellé contient « créatinin » dans l'ontologie i2b2 de l'HEGP, avec leur libellé, leur unité et leur période d'usage, en excluant les créatinines urinaires et les clairances. Les valeurs de gazométrie (créatinine sur analyseur de gaz du sang) sont à garder mais étiquetées, pour pouvoir les traiter en sensibilité.

**Fenêtre temporelle.** De 365 jours avant la date de chirurgie (`d_bloc`) à 90 jours après, ou toute la profondeur disponible si c'est plus simple pour l'EDS (l'extrait actuel va de 2000 à 2026).

**Colonnes attendues**, identiques à `final_sCr.csv` pour que le pipeline les lise sans modification : `patient_enc`, `encounter_enc`, `concept_cd`, `start_date` (date et heure, préciser le fuseau : l'extrait actuel est en heure locale malgré le suffixe +00:00), `nval_num`, `units_cd`, `NIP` (= l'identifiant REDCap fourni, pour la jointure) ; en plus : `concept_label`, `tval_char` (valeurs non numériques, « < 10 » etc.), `location_cd` ou service prescripteur si disponible, et un drapeau de méthode (laboratoire central / gaz du sang).

**Données complémentaires utiles dans la même demande** (elles manquent toutes aujourd'hui et limitent l'article) : dates et heures d'épuration extra-rénale (actes CCAM d'hémodialyse et d'hémofiltration en réanimation, ou prescriptions de CVVH), date et heure d'entrée et de sortie de réanimation, date de décès hospitalier, poids à l'admission, diurèse horaire si elle est structurée (critère urinaire KDIGO, absent de toutes les cohortes).

**Format et livraison.** Un CSV UTF-8 par table, horodatages ISO 8601, un fichier `README` donnant la date d'extraction, la requête exécutée, le nombre de patients appariés, et la version de l'entrepôt. Les fichiers restent sur le Mac, dans `Work/AKI_AORTA/PICTURE AORTA/` à côté de `final_sCr.csv` (qui sera archivé, pas écrasé).

**Exécution par toi-même, en Python, avec ton module d'appariement** (`Work/EDS HEGP/ID_MAP.py`, fonction `i2b2_idmap`, service `id_map` du CDW) : le script `pipeline_v2/eds/extract_scr_eds.py` enchaîne les cinq étapes et n'écrit aucune donnée nominative.

1. Identifiants du registre : `ipp` de `base.xlsx` et `IPP_redcap` / `NIP` de `NIP_lookup.xlsx`, avec l'année de chirurgie.
2. Appariement en trois passes avec `i2b2_idmap` : IPP → NIP (`type_x='IPP-NIP'`), puis NIP → `patient_num` (`type_x='NIP'`) sur tous les NIP candidats (issus de l'IPP, du fichier de correspondance, et l'IPP lui-même quand il est déjà un NIP), puis `FUSIONS` pour les identités fusionnées. Sortie : `eds_mapping_report.csv` (patients et appariés par année de chirurgie, et par quelle clé) et `eds_ipp_to_patient_num.csv`. C'est ce tableau qui dit si les anciens identifiants sont retrouvés ; s'ils ne le sont pas, seule l'équipe EDS peut apparier par identité.
3. Découverte des concepts : tous les `concept_cd` de `CONCEPT_DIMENSION` dont le libellé contient « CREAT », avec un drapeau urinaire/clairance, les codes déjà connus, les codes suspects, et pour chacun le nombre de mesures, la première et la dernière date d'usage et un exemple d'unité (`eds_concepts_creatinine.csv`). Le script s'arrête là en `--dry-run` pour que tu valides la liste.
4. Extraction d'`OBSERVATION_FACT` par paquets de 900 `patient_num` (limite Oracle des clauses `IN`), sur les concepts validés (`--codes`), de −365 j à +90 j autour de `d_bloc`.
5. Écriture de `final_sCr_v2.csv` au format exact de `final_sCr.csv` (`patient_enc` = `patient_num`, `NIP` = l'identifiant REDCap, clé du pipeline) plus `concept_label`, `tval_char`, `location_cd` ; `eds_README.md` avec la couverture par année.

```bash
cd "…/Work/AKI_AORTA/PICTURE AORTA/pipeline_v2"
source "../../../EDS HEGP/.venv/bin/activate"
export I2B2_USER='…' I2B2_PWD='…' I2B2_MAP_USER='…' I2B2_MAP_PASS='…'   # jamais dans un fichier
python3 eds/extract_scr_eds.py --list-schemas          # propriétaire des tables OBSERVATION_FACT / CONCEPT_DIMENSION
python3 eds/extract_scr_eds.py --schema <OWNER> --dry-run
python3 eds/extract_scr_eds.py --schema <OWNER> --codes BIO:20104,BIO:16153,BIO:1006,<codes validés>
```
Les identifiants de connexion figurent en clair dans `explore.ipynb` : à retirer du notebook et à passer par l'environnement.

**Contrôle à la réception** (script `steps/s0_pa.py`, pas de code nouveau) : relancer `python3 steps/s0_pa.py` avec le nouveau fichier et lire le pas « ≥ 2 sCr measurements » du flux ; l'objectif est que la part d'opérés inclus soit comparable avant et après 2018. Le journal imprime désormais le nombre d'opérés sans aucune créatinine post-opératoire.

## 3. Prompt à coller dans une session Claude pour préparer ou exécuter l'extraction

> Tu m'aides à ré-extraire les créatinines plasmatiques de l'entrepôt de données de santé (EDS, i2b2) de l'Hôpital Européen Georges-Pompidou pour la cohorte SOS AORTE / PICTURE AORTA (2 166 patients, chirurgie aortique 2010–2025). Contexte : l'extrait actuel `final_sCr.csv` (colonnes `patient_enc, encounter_enc, concept_cd, start_date, nval_num, units_cd, NIP`) ne contient des valeurs que pour les patients opérés après 2018 ; avant 2018, moins de 10 % des opérés sont retrouvés, parce que les identifiants REDCap existent sous deux formats (ancien NIP « 10… » et nouvel IPP « 80… ») et que l'appariement n'a pas été fait sur les anciens.
>
> Je te donne : `NIP_lookup.xlsx` (colonnes `IPP_redcap, NIP, NOM, NOM2, PRENOM, DDN, SEXE, DATE_ADMISSION, DANS_I2B2`) et la liste des concepts déjà rencontrés (`BIO:20104`, `BIO:16153`, `BIO:1006`, plus `BIO:5849`, `BIO:14791`, `BIO:14793`, `BIO:14796`, `BIO:14799`, `BIO:1104`, `BIO:26918` à vérifier).
>
> Ce que je veux : (1) la liste complète des concepts i2b2 de l'HEGP dont le libellé contient « créatinin », hors urinaire et clairance, avec libellé, unité, période d'usage et méthode (laboratoire central ou gaz du sang) ; (2) une requête (ou une requête i2b2 web client) qui ramène toutes les créatinines plasmatiques de ces patients de 365 jours avant à 90 jours après la chirurgie, en appariant d'abord par `IPP_redcap`, puis par `NIP`, puis par identité (nom, prénom, date de naissance, sexe) pour les non retrouvés ; (3) un tableau d'appariement par année de chirurgie (patients fournis, retrouvés par IPP, par NIP, par identité, non retrouvés) ; (4) le fichier de sortie au format exact de `final_sCr.csv`, plus `concept_label`, `tval_char`, `location_cd` et un drapeau de méthode, horodatages en heure locale explicitée ; (5) dans la même demande si c'est possible : dates et heures d'épuration extra-rénale (CCAM hémodialyse / hémofiltration ou prescriptions CVVH), entrées et sorties de réanimation, décès hospitalier, poids d'admission.
>
> Contraintes : aucune donnée nominative ne doit sortir de l'EDS ni de ce Mac ; n'affiche que des agrégats ; ne modifie pas `final_sCr.csv` (le nouveau fichier sera `final_sCr_v2.csv`). Si une étape dépend d'un accès que tu n'as pas (ontologie, droits d'extraction, convention EDS), écris-moi le mail ou le ticket à envoyer à l'équipe EDS, avec le cahier des charges ci-dessus.
