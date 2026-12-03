# Technischer Teil — Zweistufiger Rechenzeitantrag JUWELS Booster (Meta-Evo 3B)

Ausformulierte Vorlage für einen **zweistufigen (Two-Tiered) JSC-Rechenzeitantrag** auf dem **JUWELS Booster** (936 Knoten gesamt; je Knoten 4× NVIDIA A100 40 GB, 2× AMD EPYC 7402 = 48 physische Kerne, 512 GB RAM, 4× InfiniBand HDR200) für den Zeitraum **Montag, 07.12.2026 bis Sonntag, 31.01.2027 (exakt 56 Kalendertage / 8,0 Wochen)**:

- **Option 1 (Basis-Stufe — Eigenes Kuratiertes Set + Öffentliches SPIRE v1):** **128 Knoten × 4 A100 (`512 GPUs`)** in der regulären Partition `booster` (**19.500 Node-h / 78.000 GPU-h**).
- **Option 2 (Ausbau-Stufe — inkl. Private SPIRE-2 über Harvard/EMBL-Kooperation, ~3× größerer Korpus):** **512 Knoten × 4 A100 (`2.048 GPUs`)** in der Partition `largebooster` (**58.000 Node-h / 232.000 GPU-h**).

---

## 1. Rechenzeitbedarf (Zweistufiges Antragskonzept)

### Warum ein zweistufiger Antrag? (Kopplung an SPIRE-1 vs. Private SPIRE-2)
Um die beantragte Rechenzeit strikt bedarfsgerecht an das tatsächlich verfügbare, nicht-redundante Sequenzvolumen zu koppeln, beantragen wir zwei klar abgegrenzte Ausbaustufen innerhalb desselben **56-Tage-Projektfensters (`07.12.2026 – 31.01.2027`)**:

1. **Option 1 — Basis-Datensatz (Eigenes HZI-Set + Öffentliches SPIRE v1) auf `128 Knoten (512 GPUs)`:**
   Kombiniert unsere kuratierten prokaryotischen/viralen Sammlungen mit dem öffentlichen **SPIRE v1**-Katalog (*Searchable Planetary-scale mIcrobiome REsource*, EMBL; ~99.000 Metagenom-Proben, ~1,16 Mio. MAGs, ~16 Tbp assemblierte Contigs). Nach strengem Qualitäts-, Redundanz- und Biosafety-Filtering (Ausschluss eukaryotischer Viren) verbleiben **ca. 1,2–1,5 TB** hochdiverse, nicht-redundante Binär-Shards (`1 Byte/bp`), auf denen wir Meta-Evo (3,02 Mrd. Parameter) über **~1,18 Billionen Nukleotide (`1,18 Tbp`)** trainieren. Hierfür sind **128 Knoten (512 GPUs)** optimal dimensioniert (**19.500 Node-h / 78.000 GPU-h**).
2. **Option 2 — Erweiterter Datensatz inkl. Private SPIRE-2 (Kooperation mit Harvard / EMBL) auf `512 Knoten (2.048 GPUs)`:**
   Über eine geplante Kooperation mit Gruppen an **EMBL und Harvard** besteht die Aussicht auf Zugang zum erweiterten, noch unveröffentlichten **SPIRE-2**-Datensatz, der mit **rund 3-fachem Umfang** (~300.000 Proben, ~3,5 Mio. MAGs, ~45–50 Tbp assemblierte Contigs) die derzeit weltweit größte planetare Mikrobiom-Ressource darstellt. Nach identischer Qualitäts- und Redundanzfilterung liefert SPIRE-2 **ca. 3,6–4,5 TB** nicht-redundante Sequenz-Shards.
   - **Warum SPIRE-2 zwingend ~2.048 GPUs (`512 Knoten`) erfordert – und umgekehrt 2.048 GPUs erst mit SPIRE-2 sinnvoll sind:** Auf dem kleineren SPIRE-1-Korpus würden 2.048 GPUs lediglich zu unnötigem Mehrfach-Epoching redundanter Spezies führen. Umgekehrt erfordert die **3-fache phylogenetische Diversität von SPIRE-2** ein proportional **3× höheres Trainingsvolumen von `~3,54 Tbp`**, um Untertraining zu vermeiden und seltene Umwelt-Clades tatsächlich zu modellieren. Auf nur 128 Knoten würde sich die reine Volllast-Rechenzeit auf fast ~460 Stunden (~20 verkettete 24h-Jobs inkl. Queue-Wartezeiten) strecken und das **56-Tage-Fenster bis Ende Januar sprengen**. Mit **512 Knoten (`2.048 GPUs` in `largebooster`)** sinkt die reine Volllast-Wandzeit für alle drei Trainingsstufen trotz 3-facher Datenmenge auf **nur ~113 Stunden (5–6 koordinierte 24h-Slots)** und ist damit bis 31.01.2027 zuverlässig abschließbar (**58.000 Node-h / 232.000 GPU-h**).

---

### Wie viel Rechenzeit wird für welchen Zeitraum benötigt?

- **Gesamtzeitraum (beide Optionen):** **Montag, 07.12.2026 – Sonntag, 31.01.2027 (56 Kalendertage / 8,0 Wochen)**
  - **Option 1 (`128 Knoten / 512 GPUs`):** **2 Tage** Datentransfer & Binarisierung (`07.–08.12.2026`) + **54 GPU-Betriebstage** (`09.12.2026 – 31.01.2027`) = **19.500 Node-h (78.000 GPU-h / 936.000 Core-h)**.
  - **Option 2 (`512 Knoten / 2.048 GPUs`, bei SPIRE-2-Freigabe):** **3–4 Tage** Datentransfer & parallele Binarisierung für das 3× größere Archiv (`07.–10.12.2026`) + **52 GPU-Betriebstage** (`11.12.2026 – 31.01.2027`) = **58.000 Node-h (232.000 GPU-h / 2.784.000 Core-h)**.

#### Übersichtstabelle Option 1 (Eigenes Set + Public SPIRE v1 — `128 Knoten / 512 GPUs`, Partition `booster`)

| Projektphase & Zeitraum (`56 d`) | Kontext & Parallelität | Knoten × GPUs | Batch & Schritte (Tokens) | Wandzeit auf 128 N | Node-h | GPU-h | Core-h (48c) |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| **Prep & Transfer (`07.–08.12.`, 2 d)** | Offline-Transfer & Sharding | Login / CPU | ~1,5–3 TB `.gz` $\rightarrow$ `.bin` | ~24–48 h (0 GPU-h) | 0 | 0 | 0 |
| **Pilot & Skalierung (`09.–14.12.`, 6 d)** | `8k`, `DP=8..512` | 2–128 × 4 | NCCL- & Kurzläufe | 0,5–8 h | 1.000 | 4.000 | 48.000 |
| **Stage 1 Pretraining (`15.12.–05.01.`)** | `8k`, `CP=1, DP=512` | **128 × 4 (512)** | `GBS=1024`, 100k (`839 Gbp`) | **~62,5 h** (3× 24h) | 8.000 | 32.000 | 384.000 |
| **Stage 2a Extension (`06.01.–16.01.`)** | `64k`, `CP=4, DP=128` | **128 × 4 (512)** | `GBS=256`, 10k (`168 Gbp`) | **~31,3 h** (2× 24h) | 4.000 | 16.000 | 192.000 |
| **Stage 2b Extension (`17.01.–27.01.`)** | `128k`, `CP=4, DP=128` | **128 × 4 (512)** | `GBS=256`, 5k (`168 Gbp`) | **~48,8 h** (2–3× 24h) | 6.250 | 25.000 | 300.000 |
| **Bio-/Biosafety-Eval (`28.–31.01.`)** | Inferenz BF16 (`8k–128k`) | 1–4 × 4 | Holdout-Panels | 1–6 h | 250 | 1.000 | 12.000 |
| **Summe Option 1 (SPIRE v1)** | **2 d Prep + 54 d Compute** | **max. 128 × 4** | **~1,18 Tbp** | **~152,5 h Volllast** | **19.500** | **78.000** | **936.000** |

#### Übersichtstabelle Option 2 (inkl. Private SPIRE-2 via Harvard/EMBL — `512 Knoten / 2.048 GPUs`, Partition `largebooster`)

| Projektphase & Zeitraum (`56 d`) | Kontext & Parallelität | Knoten × GPUs | Batch & Schritte (Tokens) | Wandzeit auf 512 N | Node-h | GPU-h | Core-h (48c) |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| **Prep & Transfer (`07.–10.12.`, 4 d)** | Bulk-Transfer & Sharding | Login / CPU | ~5–8 TB `.gz` $\rightarrow$ `.bin` | ~48–72 h (0 GPU-h) | 0 | 0 | 0 |
| **Pilot & 512N-Check (`11.–16.12.`, 6 d)** | `8k`, `DP=8..2048` | 2–512 × 4 | NCCL-, Scaling- & Blend-Tests | 0,5–6 h | 2.750 | 11.000 | 132.000 |
| **Stage 1 Pretraining (`17.12.–06.01.`)** | `8k`, `CP=1, DP=2048` | **512 × 4 (2.048)** | `GBS=2048`, 150k (**`2,52 Tbp`**) | **~46,9 h** (2× 24h) | 24.000 | 96.000 | 1.152.000 |
| **Stage 2a Extension (`07.01.–16.01.`)** | `64k`, `CP=4, DP=512` | **512 × 4 (2.048)** | `GBS=512`, 15k (**`503 Gbp`**) | **~23,4 h** (1× 24h) | 12.000 | 48.000 | 576.000 |
| **Stage 2b Extension (`17.01.–27.01.`)** | `128k`, `CP=4, DP=512` | **512 × 4 (2.048)** | `GBS=512`, 7,5k (**`503 Gbp`**) | **~36,6 h** (2× 24h) | 18.750 | 75.000 | 900.000 |
| **Bio-/Biosafety-Eval (`28.–31.01.`)** | Inferenz BF16 (`8k–128k`) | 1–8 × 4 | Erweiterte SPIRE-2-Panels | 2–8 h | 500 | 2.000 | 24.000 |
| **Summe Option 2 (SPIRE-2, 3×)** | **4 d Prep + 52 d Compute** | **max. 512 × 4** | **~3,54 Tbp (3×)** | **~113 h Volllast** | **58.000** | **232.000** | **2.784.000** |

*(FLOP-Grundlage beider Stufen: Stage 1 mit selektiver Rekomputation $\approx 18{,}7\text{ GFLOP/Token}$; Stage 2a bei `64k` inkl. quadratischer Kausal-Attention & voller Rekomputation $\approx 60{,}4\text{ GFLOP/Token}$; Stage 2b bei `128k` $\approx 96{,}7\text{ GFLOP/Token}$.)*

---

## 2. Genutzte Codes, Frameworks und Tools

- **Trainings-Framework:** Wir nutzen das etablierte und auf Multi-Node-A100/InfiniBand-Systemen bis hin zu tausenden GPUs bewährte **NVIDIA Megatron-Core / Megatron-LM** (`core_r0.11.0`) innerhalb offizieller **NVIDIA NGC PyTorch Container** (`nvcr.io/nvidia/pytorch:25.02-py3`, konvertiert nach **Apptainer `.sif`**).
- **Kernel & Kommunikation:** **PyTorch 2.x** (reines **BF16** Mixed-Precision mit FP32-Master-Gewichten und FP32-Gradientenakkumulation, kein FP8), **Transformer Engine**, **FlashAttention-2** (`--attention-backend flash`), **NCCL** über InfiniBand HDR200 (`ib0`, IPoIB-Master mit `i`-Suffix auf JUWELS) sowie **Slurm (`srun` + PMIx)** mit automatischem Signal-Handling (`--signal=B:TERM@300`) und `scontrol requeue`.
- **Datenvorbereitung & Monitoring:** Eigenentwickeltes, vollständig getestetes **Rust-Streaming-CLI (`meta-evo-prep`)** ohne externe Abhängigkeiten für FASTA-Chunking, kanonisches 31-mer FracMinHash-Biosafety-Filtering (Ausschluss eukaryotischer Viren) und direkte Erzeugung von Megatron-`MMapIndexedDataset`-Shards (`.bin`/`.idx`), ergänzt um **TensorBoard**, automatisches Checkpoint-Pruning und Zero-Shot-Evaluationswerkzeuge.

---

## 3. Parallelisierung & Single-Node-Performance/-Nutzung

### Parallelisierungsstrategie (`512 GPUs` in Option 1 vs. `2.048 GPUs` in Option 2)
Da das 3,02B-Modell (`30` Layer, `H=3072`, SwiGLU `FFN=8192`, Grouped-Query Attention `24` Q-Heads / `8` KV-Groups) in BF16 lediglich **6,05 GB** für Gewichte belegt, setzen wir in **beiden Optionen `TP = 1` und `PP = 1`** ein (keine Pipeline-Bubbles, keine schichtweisen Tensor-Parallel-AllReduces):
- **Stage 1 (`8.192 bp`):** Reine **Datenparallelität** mit dem **Megatron Distributed Optimizer** (`--use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather`):
  - *Option 1 (`128 Knoten / 512 GPUs`):* `DP = 512`, `MBS = 1`, `GBS = 1.024` (`grad_accum = 2`; Optimizer-State nur **0,07 GB/GPU**).
  - *Option 2 (`512 Knoten / 2.048 GPUs`):* `DP = 2.048`, `MBS = 1`, `GBS = 2.048` (`grad_accum = 1`, `16,78 Mbp/Schritt` – für ein `3,54 Tbp`-Training ideal im kritischen Batch-Größen-Regime; Optimizer-State sinkt auf **0,02 GB/GPU**).
- **Stage 2 (`65.536 bp` & `131.072 bp`):** Hybride **2D-Parallelisierung (`CP = 4 × DP`)**:
  - Die Ring-Attention der **Context Parallelism (`CP = 4`)** läuft strikt **knotenintern** über die 4 GPUs jedes Booster-Knotens via **NVLink 3.0 (600 GB/s)** (`16k` bzw. `32k` Tokens/GPU).
  - Zwischen den Knoten laufen über InfiniBand HDR200 ausschließlich Datenparallel-Kollektive (`DP = 128`, `GBS = 256` in Option 1; `DP = 512`, `GBS = 512` in Option 2).

### Single-Node-Performance und Ressourcenauslastung
Jeder JUWELS-Booster-Knoten wird zu **100 % genutzt**:
- **GPUs:** `4 Slurm-Tasks/Knoten` (`--ntasks-per-node=4 --gres=gpu:4`), 1 Prozess pro A100-40GB-GPU (**~165–185 TFLOP/s/GPU = 53–59 % BF16-MFU** auf 1 Knoten).
- **CPU-Kerne:** Alle **48 physischen AMD-EPYC-7402-Kerne** pro Knoten (`4 × --cpus-per-task=12 = 48 Kerne`, `--threads-per-core=1`, `--cpu-bind=cores`) für je 4 DataLoader-Worker und `OMP_NUM_THREADS=4`.
- **InfiniBand-HCAs:** Alle **4 HDR200-Adapter (100 GB/s bidirektional pro Knoten)** aktiv über `ib0`.

---

## 4. Produktionsläufe, Jobgrößen und Skalierungsverhalten

### Geplante Produktionsläufe und Jobgrößen
- **Option 1 (`booster`):** **128 Knoten (512 GPUs)**, 24 h Wandzeit mit automatischem Pre-Walltime-Checkpoint + `scontrol requeue` (insgesamt 7–8 Läufe à ≤24 h).
- **Option 2 (`largebooster`):** **512 Knoten (2.048 GPUs; ~54,7 % des gesamten JUWELS Booster)** in abgestimmten `largebooster`-Zeitfenstern à 24 h (insgesamt **nur 5 Läufe à ≤24 h**: 2× für Stage 1, 1× für Stage 2a, 2× für Stage 2b).

### Skalierungsverhalten und Effizienz von 1 bis 512 Knoten (`4` $\rightarrow$ `2.048 GPUs`)
Da `TP=1, PP=1` gilt und `CP=4` das Knoten-NVLink niemals verlässt, bleibt das Kommunikationsvolumen des ring-/baum-basierten NCCL-ReduceScatter/AllGather **unabhängig von der Knotenzahl konstant bei $\approx 12{,}1\text{ GB}$ pro Schritt**:
- Auf **128 Knoten (512 GPUs, `grad_accum=2`)** beträgt die Schrittzeit in Stage 1 ~2,3 s (**~5,3 GB/s** effektiv benötigte Bandbreite vs. 100 GB/s HDR200) $\rightarrow$ **~92–96 % Skalierungseffizienz**.
- Auf **512 Knoten (2.048 GPUs, `grad_accum=1`, `GBS=2.048`)** beträgt die Schrittzeit in Stage 1 ~1,25–1,40 s (**~9 GB/s** effektiv vs. 100 GB/s HDR200, überlappt mit dem Backward-Pass; in Stage 2 bei `64k`/`128k` dauert ein Schritt ~5,6–17,5 s, sodass Kommunikation < 2 % der Schrittzeit ausmacht!) $\rightarrow$ **~86–92 % Skalierungseffizienz in Stage 1 und >93 % in Stage 2 selbst auf 2.048 GPUs**.

| Knoten (GPUs) | Partition | Stage-1 Batch (`GBS`) | Erw. TFLOP/s pro GPU (`8k` / `64k–128k`) | Parallele Skalierungseffizienz |
| :---: | :---: | :---: | :---: | :---: |
| **1 (4 GPUs)** | `develbooster` | `8` (Referenz) | ~172 / ~185 TFLOP/s | 100 % (Single-Node-Referenz) |
| **16 (64 GPUs)** | `booster` | `512` | ~167 / ~182 TFLOP/s | ~97 % |
| **128 (512 GPUs — Option 1)** | `booster` | `1.024` (`accum=2`) | **~160 / ~178 TFLOP/s** | **~93–96 %** |
| **256 (1.024 GPUs)** | `booster` / `largebooster` | `1.024` (`accum=1`) | ~155 / ~175 TFLOP/s | ~90–95 % |
| **512 (2.048 GPUs — Option 2)** | `largebooster` | `2.048` (`accum=1`) | **~149 / ~173 TFLOP/s** | **~87 % (`8k`) / ~94 % (`64k–128k`)** |

---

## 5. Speicherbedarf (GPU-VRAM & Host-RAM)

- **GPU-Speicher (pro A100 40 GB HBM2e — identisch sicher in Option 1 & Option 2):**
  - *Gewichte (BF16):* $6{,}05\text{ GB}$ | *Gradienten-Puffer:* $\approx 6{,}05\text{ GB}$
  - *Sharded Optimizer States ($36{,}3\text{ GB} / DP$):* **$0{,}07\text{ GB}$** (`DP=512`) bzw. **$0{,}02\text{ GB}$** (`DP=2048` in Option 2!)
  - *Aktivierungen (`MBS=1`, FlashAttention-2):* **~9–11 GB** in Stage 1 (`8k`) bzw. **~12–15 GB** in Stage 2 (`128k` bei `CP=4` = `32k` Tokens/GPU, `--recompute-granularity full`)
  - *Gesamt-VRAM pro GPU:* **~22–25 GB / 40 GB** (Stage 1) bzw. **~27–31 GB / 40 GB** (Stage 2).
- **Host-RAM (pro Knoten mit 512 GB DDR4):** **~40–65 GB / 512 GB RAM** (~10 %) durch Read-only-`mmap` und verteilten asynchronen Checkpoint-Puffer.

---

## 6. Datenmanagement & I/O-Strategie (Option 1 vs. Option 2)

### I/O-Verhalten und I/O-Strategie
1. **Keine kleinen Dateien im GPU-Training:** Offline-Konvertierung aller Roh-FASTAs mittels `meta-evo-prep --keep-shards` in wenige große Binär-Shards (**je ~20–50 GB**, `1 Byte/bp`) + `.idx`-Offset-Dateien während der 2 (Option 1) bzw. 4 (Option 2) Vorbereitungstage.
2. **Skalierbares `mmap`-Streaming:** Im Training erfolgt reiner Read-only-`mmap`-Zugriff mit zentral gecachten Shuffle-Indizes (`--data-cache-path`). Selbst bei **2.048 GPUs (Option 2)** beträgt der globale Datenstrom nur `16,78 Mbp` pro ~1,3 s Schritt (**~13 MB/s gesamt** über das gesamte Lustre-Dateisystem!).
3. **Asynchrones, rotiertes Checkpointing:** Paralleles `torch_dist`-Format mit `--async-save` (~40 GiB gesamt über alle Ränge, also bei 512 Knoten nur **~80 MB Schreiblast pro Knoten** alle ~15–20 Min.!) sowie automatische Rotation (`keep_last=3` + 5k-Milestones).

### Datentransfer, Scraping & Speicherplatzanforderungen im Vergleich

- **Wird Scraping benötigt?** **Nein** (in keiner der beiden Optionen). Alle Daten stammen aus regulären Bulk-Archiven (NCBI RefSeq / ENA / GTDB / EMBL-SPIRE-1 bzw. direktem institutionellen Globus/`rsync`-Transfer des kuratierten SPIRE-2-Archivs von EMBL/Harvard über die JSC-Datamover-Knoten).

| Kennzahl / Dateisystem | **Option 1: Eigenes Set + Public SPIRE v1 (`128 Knoten / 512 GPUs`)** | **Option 2: inkl. Private SPIRE-2 (`512 Knoten / 2.048 GPUs`)** |
| :--- | :--- | :--- |
| **Vorlaufszeit Transfer & Sharding** | **2 Tage** (`07.–08.12.2026`) | **4 Tage** (`07.–10.12.2026`) |
| **Inbound-Transfer (`.fna.gz`)** | **ca. 1,5–3,0 TB** | **ca. 5,0–8,5 TB** (~3× größerer SPIRE-2-Korpus) |
| **Aktive `.bin`/`.idx`-Shards (`8k/64k/128k`)** | **ca. 1,2–1,5 TB** | **ca. 3,6–4,5 TB** |
| **Outbound-Transfer (Modell-Releases)** | **< 35 GB** (~6 GB BF16 je Stufe + CSV/TB) | **< 50 GB** (~6 GB BF16 je Stufe + CSV/TB) |
| **`$HOME`-Bedarf** | **< 5 GB** | **< 5 GB** |
| **`/p/project`-Bedarf (permanent)** | **500 GB** (Container, `.kidx`, Milestones, Exporte) | **1,0 TB** (Container, `.kidx`, erweiterte Milestones & Exporte) |
| **`/p/scratch` / `/p/largedata` (Peak)** | **5,0 TB** (inkl. temporärem `.gz`-Staging an Tag 1–2) | **15,0 TB** (~4,5 TB Shards + ~130 GB Ckpts + ~9 TB temp. `.gz`-Staging an Tag 1–4) |
