# Evaluation report

Task: rag

Queries: 6111
Queries whose own image was held out: 6111
Nearest-answer exact match: 0.4410
Mean token F1: 0.4544
Yes/no accuracy: 0.5747 on 3360 questions (majority baseline 0.5399, label `yes`)
Open-ended exact match: 0.2777 on 2751 questions (majority baseline 0.0000, label `yes`; the overall majority answer is compared with open-ended answers, so a yes/no label scores 0)
Open-ended mean token F1: 0.3074

## Exact matches

- Q: does mycobacterium avium infection in a duodenal biopsy from a patient with aids show massive intracellular macrophage infection with acid-fast organisms filamentous and pink in this acid-fast stain preparation?
  - gold: yes
  - prediction: yes
- Q: does pbf show branching papillae having flbrovascular stalk covered by a single layer of cuboidal cells having ground-glass nuclei?
  - gold: no
  - prediction: no
- Q: is chematic mechanisms involved in pathogenesis of two main types of diabetes mellitus?
  - gold: yes
  - prediction: yes
- Q: are there inadequate t cells to mount a granulomatous response?
  - gold: yes
  - prediction: yes
- Q: does the trabecular bone forming the marrow space show trabeculae with osteoclastic activity at the margins?
  - gold: yes
  - prediction: yes

## Errors

- Q: what are positively charged, thus allowing the compaction of the negatively charged dna?
  - gold: the histone subunits
  - prediction: the cell membrane and the extracellular matrix proteins
- Q: how are the histone subunits charged?
  - gold: positively charged
  - prediction: no
- Q: what is showing increased eosinophilia of cytoplasm, and swelling of occasional cells?
  - gold: early (reversible) ischemic injury
  - prediction: hepatoctye injury in fatty liver disease
- Q: what shows branching papillae having flbrovascular stalk covered by a single layer of cuboidal cells having ground-glass nuclei?
  - gold: microscopy
  - prediction: no
- Q: does microscopy show branching papillae having flbrovascular stalk covered by a single layer of cuboidal cells having ground-glass nuclei?
  - gold: yes
  - prediction: no
- Q: what is involvedd in pathogenesis of two main types of diabetes mellitus?
  - gold: chematic mechanisms
  - prediction: oedema
- Q: what is chematic mechanisms involved in?
  - gold: pathogenesis of two main types of diabetes mellitus
  - prediction: oedema
- Q: are numbers in the illustrations involved in pathogenesis of two main types of diabetes mellitus?
  - gold: no
  - prediction: yes

## Discussion

What worked, what did not, and the limitations of this run are discussed in docs/evaluation.md.
