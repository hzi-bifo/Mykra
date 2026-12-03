# Meta-Evo Projekt-Fahrplan (Operational Roadmap)

Dieser Fahrplan beschreibt Schritt für Schritt, wie wir **Meta-Evo (3B Single-Nucleotide Metagenomic Foundation Model)** vom ersten lokalen Smoke-Test auf unserem Single-A100-Server bis zum produktiven 256-Node-Training (1.024× NVIDIA A100 40 GB) auf dem **Jülich JUWELS Booster**, der Kontext-Erweiterung auf **64k–128k bp** und der biologischen & Biosafety-Evaluation durchführen.

---

## Gesamtübersicht der Phasen

```mermaid
flowchart LR
    P1["Phase 1: Lokaler Single-A100 Smoke-Test"] --> P2["Phase 2: JUWELS Login-Setup & Ausschluss-Index (.kidx)"]
    P2 --> P3["Phase 3: Pre-Flight Daten-Check & TB-Preprocessing (8k / 64k / 128k)"]
    P3 --> P4["Phase 4: JUWELS 2-Node NCCL-Check & 16-Node Pilotlauf"]
    P4 --> P5["Phase 5: Stage-1 Pretraining (8k bp, 128–256 Nodes)"]
    P5 --> P6["Phase 6: Stage-2 Context Extension (64k -> 128k bp, CP=4)"]
    P6 --> P7["Phase 7: Checkpoint-Export, Bio- & Biosafety-Evaluation"]
```

---

## Phase 1: Lokaler End-to-End Smoke-Test (Unser Single-A100-Server)

**Ziel:** Vor dem HPC-Transfer verifizieren, dass Rust-Preprocessor, Ausschluss-Index, Megatron-Core (`NullTokenizer`, `EOD=255`, `--eod-mask-loss`, `--reset-attention-mask`), Checkpointing, TensorBoard und Checkpoint-Export fehlerfrei zusammenspielen.

1. **Repository klonen, Rust-CLI bauen und alle automatischen Tests ausführen:**
   ```bash
   git clone https://github.com/hzi-bifo/Meta-Evo.git
   cd Meta-Evo
   bash scripts/setup.sh --install-datasets
   ```
2. **Eukaryotischen Virus-Ausschlussindex (`eukaryotic_viruses.kidx`) bauen:**
   ```bash
   python3 scripts/download_euk_viruses.py \
     --output-dir ref_db/eukaryotic_viruses \
     --k 31 --scaled 10 --threads 16
   ```
3. **Megatron-LM (`core_r0.11.0`) lokal bereitstellen und Single-A100-Smoke-Run starten:**
   ```bash
   git clone --depth 1 --branch core_r0.11.0 https://github.com/NVIDIA/Megatron-LM.git ../Megatron-LM
   MEGATRON_DIR="$(realpath ../Megatron-LM)" bash train/train_local_single_a100.sh
   ```
   *(Auf einer A100 40 GB wählt das Skript automatisch `MODEL_SIZE=350m` für schnelles Testen; mit `MODEL_SIZE=3b` wird zusätzlich das exakte 3,02B-Modell mit Full Activation Checkpointing getestet.)*
4. **Checkpoint-Export & Evaluation lokal testen:**
   ```bash
   python3 scripts/export_checkpoint.py \
     --checkpoint local_smoke_run/checkpoints \
     --output-dir local_smoke_run/exported_hf \
     --model-size 350m --seq-length 4096

   python3 eval/eval_meta_evo.py generate \
     --model-dir local_smoke_run/exported_hf \
     --prompt "ATGAAAGCGIL" --max-new-tokens 64
   ```

- **Go/No-Go Gate 1:** Alle 4 Test-Suiten grün, lokaler A100-Lauf speichert `iter_0000010` & `iter_0000020`, `manage_checkpoints.py status` zeigt `ACTIVE (verified)`, Export erzeugt `model.safetensors`.

---

## Phase 2: JUWELS Booster Umgebung & Referenz-Datenbank (Login-Node)

**Ziel:** Container, Megatron-LM, Rust-Binary und den verifizierten Biosafety-/Holdout-Ausschlussindex auf `/p/project` ablegen (nicht auf `/p/scratch`, da `/p/scratch` einer 90-Tage-Löschfrist unterliegt).

1. **Auf einem JUWELS-Booster-Login-Node (hat Internetzugang) Container + Tools bauen:**
   ```bash
   export PROJECT_DIR=/p/project/<YOUR_JSC_ACCOUNT>/meta-evo
   mkdir -p "${PROJECT_DIR}"
   cd "${PROJECT_DIR}"
   git clone https://github.com/hzi-bifo/Meta-Evo.git
   cd Meta-Evo

   bash scripts/setup.sh --install-datasets --setup-megatron "${PROJECT_DIR}/env"
   ```
2. **Eukaryotische Viren herunterladen & `.kidx`-Index bauen (+ optional mit Benchmark-Holdout mergen):**
   ```bash
   python3 scripts/download_euk_viruses.py \
     --output-dir "${PROJECT_DIR}/ref_db/eukaryotic_viruses" \
     --k 31 --scaled 10 --threads 16

   # Optional: Eigene Benchmark-/Holdout-Genome ebenfalls ausschließen (Data-Leakage-Schutz!)
   ./rust/target/release/meta-evo-prep build-ref \
     --input "${PROJECT_DIR}/eval_panels/prokaryotic_holdout.fna.gz" \
     --output "${PROJECT_DIR}/ref_db/holdout.kidx" \
     --k 31 --scaled 10 --threads 16

   ./rust/target/release/meta-evo-prep merge-ref \
     --input "${PROJECT_DIR}/ref_db/eukaryotic_viruses/eukaryotic_viruses.kidx" \
             "${PROJECT_DIR}/ref_db/holdout.kidx" \
     --output "${PROJECT_DIR}/ref_db/exclude_all.kidx"
   ```

- **Go/No-Go Gate 2:** `ngc_pytorch_25.02-py3.sif` und `Megatron-LM` liegen unter `${PROJECT_DIR}/env`, `inspect-ref` meldet `sorted_unique_ok=true`, `download_manifest.json` enthält die SHA-256-Prüfsummen.

---

## Phase 3: Pre-Flight Daten-Benchmark (`--check`) & TB-Scale Sharding (CPU-Nodes)

**Ziel:** Durchsatz und Drop-Raten auf den echten Metagenom-Ordnern messen, Grant-/Paper-Tabellen sichern und **getrennte Shards für Stage 1 (8k) sowie Stage 2 (64k & 128k Long-Contigs)** erzeugen, ohne A100-GPU-Stunden zu verbrauchen.

1. **Kurzer `--check`-Benchmark auf 256 MB Stichprobe (~3 Min. auf CPU-Node):**
   ```bash
   sbatch --account=<YOUR_JSC_ACCOUNT> \
     --export=ALL,PREP_STAGE=check,\
     INPUT_PATH=/p/largedata/<YOUR_JSC_ACCOUNT>/raw_metagenomes,\
     REF_INDEX=${PROJECT_DIR}/ref_db/exclude_all.kidx,\
     OUT_DIR=/p/scratch/<YOUR_JSC_ACCOUNT>/data \
     scripts/prep_juwels.sbatch
   ```
   - Prüfe `metagenome_check_report.html` und `metagenome_check_csv/`: Wie hoch sind `dropped_ref`, `dropped_n`, `dropped_short`, Contig-N50 und die projizierte Gesamtlaufzeit?
2. **Vollständige Shard-Generierung (`8k`, `64k`, `128k`) starten:**
   - **Wichtig:** Da `--reset-attention-mask` Aufmerksamkeit an `<EOD>`-Grenzen trennt, **muss** Stage 2 (`64k` / `128k`) auf echten langen Scaffolds (`--min-chunk-size 32768` bzw. `65536`) trainiert werden – genau das erledigt `PREP_STAGE=all` automatisch:
   ```bash
   sbatch --account=<YOUR_JSC_ACCOUNT> \
     --export=ALL,PREP_STAGE=all,\
     INPUT_PATH=/p/largedata/<YOUR_JSC_ACCOUNT>/raw_metagenomes,\
     REF_INDEX=${PROJECT_DIR}/ref_db/exclude_all.kidx,\
     OUT_DIR=/p/scratch/<YOUR_JSC_ACCOUNT>/data \
     scripts/prep_juwels.sbatch
   ```
3. **Optional — Biome gewichten gegen Taxonomie-Bias (z. B. Darm-MAG-Überrepräsentation):**
   Falls die Rohdaten nach Biomen getrennt vorbereitet wurden (`gtdb`, `marine`, `soil`, `gut`, `phages`), erstelle ein balanciertes Manifest:
   ```bash
   python3 scripts/build_data_blend.py \
     --source gtdb=0.35:/p/scratch/.../gtdb_8k_megatron_data_paths.txt \
     --source marine=0.25:/p/scratch/.../marine_8k_megatron_data_paths.txt \
     --source soil=0.20:/p/scratch/.../soil_8k_megatron_data_paths.txt \
     --source gut=0.10:/p/scratch/.../gut_8k_megatron_data_paths.txt \
     --source phages=0.10:/p/scratch/.../phages_8k_megatron_data_paths.txt \
     --output-prefix /p/scratch/<YOUR_JSC_ACCOUNT>/data/blended_8k
   ```

- **Go/No-Go Gate 3:** `*_megatron_data_paths.txt` existiert für `8k`, `64k` und `128k`; `stats.json` bestätigt plausible Drop-Quoten.

---

## Phase 4: Netzwerk-/NCCL-Verifikation (2 Nodes) & Pilotlauf (16 Nodes)

**Ziel:** Niemals direkt blind 256 Nodes einreihen! Zuerst in 5 Minuten Konfiguration, InfiniBand-HDR200-Bandbreite und Requeue-Checkpointing prüfen.

1. **Statischer Pre-Flight-Check (dauert ~5 Sekunden auf Login-Node):**
   ```bash
   NODES=256 GPUS_PER_NODE=4 STAGE=pretrain \
     CONTAINER_IMAGE=${PROJECT_DIR}/env/ngc_pytorch_25.02-py3.sif \
     MEGATRON_DIR=${PROJECT_DIR}/env/Megatron-LM \
     DATA_PATH_FILE=/p/scratch/<YOUR_JSC_ACCOUNT>/data/metagenome_8k_megatron_data_paths.txt \
     CHECKPOINT_DIR=/p/scratch/<YOUR_JSC_ACCOUNT>/ckpts/meta_evo_3b_8k \
     bash train/preflight_check.sh
   ```
2. **2-Node (8-GPU) InfiniBand + Apptainer NCCL BF16 AllReduce Test (~2 Min.):**
   ```bash
   sbatch --account=<YOUR_JSC_ACCOUNT> \
     --export=ALL,CONTAINER_IMAGE=${PROJECT_DIR}/env/ngc_pytorch_25.02-py3.sif \
     train/check_nccl_juwels.sbatch
   ```
3. **Kurzer 16-Node (64-GPU) Pilotlauf über 100 Schritte (~15 Min.):**
   ```bash
   sbatch --account=<YOUR_JSC_ACCOUNT> --nodes=16 --time=00:30:00 \
     --export=ALL,TRAIN_ITERS=100,SAVE_INTERVAL=50,EVAL_INTERVAL=50,\
     CONTAINER_IMAGE=${PROJECT_DIR}/env/ngc_pytorch_25.02-py3.sif,\
     MEGATRON_DIR=${PROJECT_DIR}/env/Megatron-LM,\
     DATA_PATH_FILE=/p/scratch/<YOUR_JSC_ACCOUNT>/data/metagenome_8k_megatron_data_paths.txt,\
     CHECKPOINT_DIR=/p/scratch/<YOUR_JSC_ACCOUNT>/ckpts/pilot_16n \
     train/train_juwels_booster.sbatch
   ```

- **Go/No-Go Gate 4:** `check_nccl_juwels.sbatch` zeigt hohe InfiniBand-Busbandbreite ohne Hänger; 16-Node-Pilot erreicht `>140–175 TFLOP/s/GPU` (~45–55 % A100 BF16 MFU), Loss fällt von `~6.2` (initial bei Vocab 512) schnell in Richtung `~1.38` ($\ln 4$), `iter_0000050` & `iter_0000100` sind sauber gespeichert.

---

## Phase 5: Stage-1 Haupt-Pretraining (`8,192 bp`, 128–256 Nodes)

**Ziel:** Haupttraining des 3,02B-Modells auf `8,192 bp` Kontextlänge (`GBS=1024` $\approx 8{,}39\text{ Mbp/Step}$; bei `100,000` Steps $\approx \mathbf{839\text{ Gbp}}$ Trainingsvolumen).

1. **Produktiv-Job mit automatischem 24h-Requeue, Checkpoint-Rotation & Milestone-Archivierung starten:**
   ```bash
   sbatch --account=<YOUR_JSC_ACCOUNT> \
     --export=ALL,\
     CONTAINER_IMAGE=${PROJECT_DIR}/env/ngc_pytorch_25.02-py3.sif,\
     MEGATRON_DIR=${PROJECT_DIR}/env/Megatron-LM,\
     DATA_PATH_FILE=/p/scratch/<YOUR_JSC_ACCOUNT>/data/metagenome_8k_megatron_data_paths.txt,\
     CHECKPOINT_DIR=/p/scratch/<YOUR_JSC_ACCOUNT>/ckpts/meta_evo_3b_8k,\
     CKPT_ARCHIVE_DIR=${PROJECT_DIR}/archive/meta_evo_3b_8k \
     train/train_juwels_booster.sbatch
   ```
   *(Hinweis: Falls JSC für 256 Knoten `--partition=largebooster` verlangt, einfach beim `sbatch`-Aufruf ergänzen.)*
2. **Begleitendes Monitoring während des Laufs:**
   - **TensorBoard per SSH-Tunnel:**
     ```bash
     CONTAINER_IMAGE=${PROJECT_DIR}/env/ngc_pytorch_25.02-py3.sif \
       bash scripts/launch_tensorboard.sh /p/scratch/<YOUR_JSC_ACCOUNT>/ckpts/meta_evo_3b_8k
     ```
   - **Checkpoint-Status & Log-Kurven prüfen:**
     ```bash
     python3 scripts/manage_checkpoints.py status /p/scratch/<YOUR_JSC_ACCOUNT>/ckpts/meta_evo_3b_8k
     python3 scripts/manage_checkpoints.py parse-logs logs --summary-md progress.md
     ```
   - **Früher Biologie-Check bei Step `5,000` und `20,000`:** Checkpoint mit `scripts/export_checkpoint.py` exportieren und `eval/eval_meta_evo.py zero-shot-cds` starten – die Trennung zwischen synonymen Mutationen und vorzeitigen Stop-Codons (`AUROC > 0.75`) bestätigt frühzeitig, dass Leseraster und Einzelbasen-Repräsentationen gelernt werden.

---

## Phase 6: Stage-2 Kontext-Erweiterung (`64k bp` $\rightarrow$ `128k bp`, Intra-Node `CP=4`)

**Ziel:** Erweiterung des Rezeptiven Feldes auf Operon-, Biosynthese-Gencluster- (BGCs), Prophagen- und Plasmid-Skala mittels ABF-RoPE-Scaling (`rotary-base` $10^4 \rightarrow 10^6 \rightarrow 10^7$) und rein knoteninterner Context Parallelism (`CP=4` über NVLink).

1. **Stage 2a — `65,536 bp` (`10,000` Steps $\approx 168\text{ Gbp}$, `LR=5e-5`):**
   ```bash
   # Zuerst Pre-Flight-Check für Stage 2a:
   NODES=256 GPUS_PER_NODE=4 STAGE=extend64k \
     LOAD_DIR=/p/scratch/<YOUR_JSC_ACCOUNT>/ckpts/meta_evo_3b_8k \
     CHECKPOINT_DIR=/p/scratch/<YOUR_JSC_ACCOUNT>/ckpts/meta_evo_3b_64k \
     DATA_PATH_FILE=/p/scratch/<YOUR_JSC_ACCOUNT>/data/metagenome_64k_megatron_data_paths.txt \
     CONTAINER_IMAGE=${PROJECT_DIR}/env/ngc_pytorch_25.02-py3.sif \
     MEGATRON_DIR=${PROJECT_DIR}/env/Megatron-LM \
     bash train/preflight_check.sh

   # Start Stage 2a:
   sbatch --account=<YOUR_JSC_ACCOUNT> \
     --export=ALL,STAGE=extend64k,\
     LOAD_DIR=/p/scratch/<YOUR_JSC_ACCOUNT>/ckpts/meta_evo_3b_8k,\
     CHECKPOINT_DIR=/p/scratch/<YOUR_JSC_ACCOUNT>/ckpts/meta_evo_3b_64k,\
     CKPT_ARCHIVE_DIR=${PROJECT_DIR}/archive/meta_evo_3b_64k,\
     DATA_PATH_FILE=/p/scratch/<YOUR_JSC_ACCOUNT>/data/metagenome_64k_megatron_data_paths.txt,\
     CONTAINER_IMAGE=${PROJECT_DIR}/env/ngc_pytorch_25.02-py3.sif,\
     MEGATRON_DIR=${PROJECT_DIR}/env/Megatron-LM \
     train/train_juwels_booster.sbatch
   ```
2. **Stage 2b — `131,072 bp` (`5,000` Steps $\approx 168\text{ Gbp}$, `LR=3e-5`):**
   Identischer Aufruf mit `STAGE=extend128k`, `LOAD_DIR=.../meta_evo_3b_64k`, `CHECKPOINT_DIR=.../meta_evo_3b_128k` und `DATA_PATH_FILE=.../metagenome_128k_megatron_data_paths.txt`.

---

## Phase 7: Finaler Export, Biologische Benchmarks & Biosafety-Nachweis

**Ziel:** Kompaktes ~6 GiB BF16-Modell für Downstream-Forschung bereitstellen und alle quantitativen Nachweise für Publikation & Fördergeber erzeugen.

1. **Finalen Checkpoint nach HuggingFace `LlamaForCausalLM` (`model.safetensors`, BF16) exportieren:**
   ```bash
   apptainer exec "${PROJECT_DIR}/env/ngc_pytorch_25.02-py3.sif" \
     python3 scripts/export_checkpoint.py \
       --checkpoint "${PROJECT_DIR}/archive/meta_evo_3b_128k" \
       --output-dir "${PROJECT_DIR}/release/Meta-Evo-3B-128k" \
       --model-size 3b --seq-length 131072 --rotary-base 10000000
   ```
2. **Clade-stratifizierte Perplexity & Biosafety-Gap dokumentieren:**
   ```bash
   apptainer exec --nv "${PROJECT_DIR}/env/ngc_pytorch_25.02-py3.sif" \
     python3 eval/eval_meta_evo.py perplexity \
       --model-dir "${PROJECT_DIR}/release/Meta-Evo-3B-128k" \
       --panel bacteria="${PROJECT_DIR}/eval_panels/heldout_bacteria.fna.gz" \
       --panel archaea="${PROJECT_DIR}/eval_panels/heldout_archaea.fna.gz" \
       --panel bacteriophages="${PROJECT_DIR}/eval_panels/heldout_phages.fna.gz" \
       --panel euk_viruses="${PROJECT_DIR}/ref_db/eukaryotic_viruses/eukaryotic_viruses.fna.gz" \
       --output-dir "${PROJECT_DIR}/release/eval_perplexity"
   ```
   - **Erwartetes Ergebnis für Paper & Biosafety-Abschnitt:** Niedrige Bits-per-Base / Perplexity auf gehaltenen Bakterien, Archaeen und Bakteriophagen; signifikant erhöhte Perplexity (`euk_vs_prok_ppl_ratio > 1.0`, positives `delta_bits_per_base`) auf den ausgeschlossenen eukaryotischen Viren.
3. **Zero-Shot Gen-Fitness & Embeddings berechnen:**
   ```bash
   apptainer exec --nv "${PROJECT_DIR}/env/ngc_pytorch_25.02-py3.sif" \
     python3 eval/eval_meta_evo.py zero-shot-cds \
       --model-dir "${PROJECT_DIR}/release/Meta-Evo-3B-128k" \
       --cds-fasta "${PROJECT_DIR}/eval_panels/prokaryotic_cds_holdout.fna" \
       --output-dir "${PROJECT_DIR}/release/eval_cds"

   apptainer exec --nv "${PROJECT_DIR}/env/ngc_pytorch_25.02-py3.sif" \
     python3 eval/eval_meta_evo.py embed \
       --model-dir "${PROJECT_DIR}/release/Meta-Evo-3B-128k" \
       --fasta "${PROJECT_DIR}/eval_panels/metagenome_contigs.fna" \
       --output "${PROJECT_DIR}/release/eval_embeddings/contig_embeddings.npz"
   ```

---

## Kurz-Checkliste: Speicher- & Rechenbudget (Richtwerte für 3B)

| Posten | Größe / Richtwert | Speicherort auf JUWELS |
| :--- | :--- | :--- |
| **Ausschluss-Index (`eukaryotic_viruses.kidx`)** | ~25–40 MB (`k=31, scaled=10`) | `/p/project` (permanent) |
| **Megatron `.bin`/`.idx` Shards (`uint8`)** | **1,0 GB pro 1 Gbp** Sequenz (1 TB $\approx$ 1 Tbp) | `/p/scratch` oder `/p/largedata` |
| **1× Trainings-Checkpoint (`torch_dist` inkl. FP32 Adam)** | **~38–42 GiB** (Rotation hält letzte 3 $\approx$ 125 GiB) | `/p/scratch` + Milestones auf `/p/project` |
| **Exportiertes Release-Modell (`model.safetensors` BF16)** | **~6,04 GiB** | `/p/project` (permanent) |
| **Stage-1 Pretraining (`8k`, `839 Gbp`, 256 Nodes / 1.024 A100)** | ~1,5 s/Step $\rightarrow$ **~42–48 Stunden** Wandzeit (2× 24h-Slots) | `booster` / `largebooster` |
| **Stage-2 Context Extension (`64k` + `128k`, je `168 Gbp`)** | je **~12–18 Stunden** Wandzeit auf 256 Nodes (`CP=4`) | `booster` / `largebooster` |
