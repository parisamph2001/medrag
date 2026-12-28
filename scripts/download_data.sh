#!/usr/bin/env bash
# Downloads MedQuAD (CC BY 4.0) and the TREC 2017 LiveQA medical test set into data/.
set -euo pipefail
mkdir -p data && cd data
[ -d MedQuAD ] || git clone --depth 1 https://github.com/abachaa/MedQuAD.git
[ -d LiveQA_MedicalTask_TREC2017 ] || git clone --depth 1 https://github.com/abachaa/LiveQA_MedicalTask_TREC2017.git
cd MedQuAD && [ -d qrels ] || unzip -q QA-TestSet-LiveQA-Med-Qrels-2479-Answers.zip -d qrels
echo "data ready"
