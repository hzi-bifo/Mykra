# Technischer Teil — Rechenzeitantrag JUWELS Booster (Meta-Evo 3B)

Ausformulierte Vorlage für die technischen Abschnitte des JSC-Rechenzeitantrags (**Rechenzeitbedarf, Software & Parallelisierung, Skalierung, Speicherbedarf und Datenmanagement**), exakt abgestimmt auf **128 Knoten × 4 NVIDIA A100 40 GB (512 GPUs)** des **JUWELS Booster** (je Knoten: 2× AMD EPYC 7402 = 48 physische Kerne, 512 GB RAM, 4× InfiniBand HDR200) im Zeitraum **07.12.2026 bis 31.01.2027 (56 Kalendertage / 8 Wochen)**.

---

## 1. Rechenzeitbedarf

### Wie viel Rechenzeit wird für welchen Zeitraum benötigt?

- **Beantragter Projektzeitraum:** **Montag, 07.12.2026 bis Sonntag, 31.01.2027** (**exakt 56 Kalendertage / 8,0 Wochen**), gegliedert in:
  - **2 Vorbereitungstage (`07.12. – 08.12.2026`):** Bulk-Datentransfer auf JUWELS, Bereitstellung des NGC-Apptainer-Containers sowie CPU-basiertes Streaming-Filtering und Binarisierung (`.bin`/`.idx`-Shards).
  - **54 aktive GPU-Betriebstage (`09.12.2026 – 31.01.2027`):** Produktive Trainings-, Kontext-Erweiterungs- und Evaluationsläufe auf bis zu **128 Booster-Knoten (512 GPUs)** in der regulären `booster`-Partition.
- **Beantragtes Rechenzeitkontingent:** **19.500 Booster-Node-Stunden** (**78.000 GPU-Stunden** bzw. **936.000 Core-Stunden** bei 48 physischen CPU-Kernen pro Knoten). Auf 128 Knoten entspricht dies **~152,5 Stunden reiner Volllast-Wandzeit (~6,4 Volllast-Tage)**, die sich über **7–8 verkettete 24h-Slurm-Läufe** inkl. normaler Queue-Wartezeiten und Zwischen-Validierungen entspannt und fehlertolerant auf das 54-Tage-Rechenfenster verteilen. *(Zum Vergleich: 1 Volllast-Tag auf 128 Knoten entspricht 3.072 Node-h / 12.288 GPU-h; das beantragte Kontingent belegt damit im Mittel nur ca. 11,8 % einer 128-Knoten-Dauerbelegung über die 54 Rechentage.)*

Das Gesamttrainingsvolumen für **Meta-Evo (3,02 Mrd. Parameter)** umfasst **ca. 1,18 Billionen Nukleotide (1,18 Tbp)**:
1. **Stage 1 — Basis-Pretraining (`8.192 bp` Kontextlänge, `128 Knoten / 512 GPUs`):** `100.000` Optimierungsschritte bei Global Batch Size `1.024` (`MBS=1`, `DP=512`, `grad_accum=2`; $8{,}39\text{ Mbp/Schritt} = 838{,}9\text{ Gbp}$). Bei selektiver Aktivierungs-Rekomputation ($\approx 6{,}2\, N D \approx 1{,}57 \times 10^{22}\text{ FLOPs}$) und konservativ ~150–160 TFLOP/s pro A100 GPU (~50 % BF16-MFU inkl. I/O-, Evaluations- und Requeue-Overhead) ergibt sich ein Bedarf von **8.000 Node-h (32.000 GPU-h; ~62,5 h Wandzeit = 3× 24h-Slot)**.
2. **Stage 2a — Kontext-Erweiterung auf `65.536 bp` (`128 Knoten / 512 GPUs`, `CP=4`):** `10.000` Schritte bei Global Batch Size `256` (`MBS=1`, `CP=4`, `DP=128`, `grad_accum=2`; $16{,}78\text{ Mbp/Schritt} = 167{,}8\text{ Gbp}$). Unter Einschluss der quadratischen Kausal-Attention-Terme und vollständiger Aktivierungs-Rekomputation ($\approx 60{,}4\text{ GFLOP/Token} \rightarrow 1{,}01 \times 10^{22}\text{ FLOPs}$, ~175 TFLOP/s/GPU Hardware-Durchsatz dank FlashAttention-2) ergibt sich ein Bedarf von **4.000 Node-h (16.000 GPU-h; ~31 h Wandzeit = 2× 24h-Slot)**.
3. **Stage 2b — Kontext-Erweiterung auf `131.072 bp` (`128 Knoten / 512 GPUs`, `CP=4`):** `5.000` Schritte bei Global Batch Size `256` (`MBS=1`, `CP=4`, `DP=128`, `grad_accum=2`; $33{,}55\text{ Mbp/Schritt} = 167{,}8\text{ Gbp}$; $\approx 96{,}7\text{ GFLOP/Token} \rightarrow 1{,}62 \times 10^{22}\text{ FLOPs}$), entsprechend **6.250 Node-h (25.000 GPU-h; ~49 h Wandzeit = 2–3× 24h-Slot)**.
4. **Pilot-/Skalierungstests, Daten-Blending-Ablationen & Evaluation:** **1.250 Node-h (5.000 GPU-h)** für initiale 2–128-Knoten-Verifikationsläufe (`09.12.–13.12.2026`) sowie abschließende Clade-Perplexity- und Zero-Shot-Benchmarks (`Ende Januar 2027`).

| Projektphase & Zeitraum (`56 Tage gesamt`) | Kontext & Parallelität | Knoten × GPUs | Schritte (Tokens) | Wandzeit auf Zielgröße | Node-h | GPU-h | Core-h (48c) |
| :--- | :--- | :---: | :---: | :---: | ---: | ---: | ---: |
| **Prep & Transfer (`07.12.–08.12.`, 2 d)** | Offline-Transfer & Sharding | Login / CPU | Rohdaten $\rightarrow$ `.bin`/`.idx` | ~24–48 h (kein GPU-Bedarf) | 0 | 0 | 0 |
| **Pilot & Skalierung (`09.12.–14.12.`, 6 d)** | `8k`, `DP=8..512` | 2–128 × 4 | NCCL- & Kurzläufe | 0,5–8 h | 1.000 | 4.000 | 48.000 |
| **Stage 1 Pretraining (`15.12.–05.01.`, 22 d)** | `8k`, `CP=1, DP=512` | **128 × 4 (512)** | 100.000 (`839 Gbp`) | **~62,5 h** (3× 24h-Slot) | 8.000 | 32.000 | 384.000 |
| **Stage 2a Extension (`06.01.–16.01.`, 11 d)** | `64k`, `CP=4, DP=128` | **128 × 4 (512)** | 10.000 (`168 Gbp`) | **~31,3 h** (2× 24h-Slot) | 4.000 | 16.000 | 192.000 |
| **Stage 2b Extension (`17.01.–27.01.`, 11 d)** | `128k`, `CP=4, DP=128` | **128 × 4 (512)** | 5.000 (`168 Gbp`) | **~48,8 h** (2–3× 24h-Slot) | 6.250 | 25.000 | 300.000 |
| **Bio-/Biosafety-Eval (`28.01.–31.01.`, 4 d)** | Inferenz BF16 (`8k–128k`) | 1–4 × 4 | Holdout-Panels | 1–6 h | 250 | 1.000 | 12.000 |
| **Gesamtsumme (`07.12.2026 – 31.01.2027`)** | **2 d Prep + 54 d Compute** | **max. 128 × 4** | **~1,18 Tbp** | **~152,5 h Volllast** | **19.500** | **78.000** | **936.000** |

---

## 2. Genutzte Codes, Frameworks und Tools

- **Trainings-Framework:** Wir nutzen das etablierte und auf Multi-Node-A100/InfiniBand-Systemen umfassend evaluierte **NVIDIA Megatron-Core / Megatron-LM** (`core_r0.11.0`) innerhalb offizieller **NVIDIA NGC PyTorch Container** (`nvcr.io/nvidia/pytorch:25.02-py3`, konvertiert nach **Apptainer `.sif`**).
- **Kernel & Kommunikation:** **PyTorch 2.x** (reines **BF16** Mixed-Precision mit FP32-Master-Gewichten und FP32-Gradientenakkumulation, kein FP8), **Transformer Engine**, **FlashAttention-2** (`--attention-backend flash`), **NCCL** über InfiniBand HDR200 (`ib0`, IPoIB-Master mit `i`-Suffix auf JUWELS) sowie **Slurm (`srun` + PMIx)** mit automatischem Signal-Handling (`--signal=B:TERM@300`) und `scontrol requeue`.
- **Datenvorbereitung & Evaluation:** Eigenentwickeltes, vollständig getestetes **Rust-Streaming-CLI (`meta-evo-prep`)** ohne externe Abhängigkeiten für schnelles FASTA-Chunking, kanonisches 31-mer FracMinHash-Biosafety-Filtering (Ausschluss eukaryotischer Viren) und direkte Erzeugung von Megatron-`MMapIndexedDataset`-Shards (`.bin`/`.idx`), ergänzt um **TensorBoard** sowie Skripte für Checkpoint-Rotation, HuggingFace-BF16-Export und Zero-Shot-Evaluation.

---

## 3. Parallelisierung & Single-Node-Performance/-Nutzung

### Parallelisierungsstrategie
Da ein 3,02B-Modell (`30` Layer, `H=3072`, SwiGLU `FFN=8192`, Grouped-Query Attention `24` Q-Heads / `8` KV-Groups) in BF16 lediglich **6,05 GB** für Parameter benötigt, setzen wir bewusst **`TP = 1` und `PP = 1`** ein. Dies eliminiert Pipeline-Bubbles und schichtweise Tensor-Parallel-AllReduces vollständig:
- **Stage 1 (`8.192 bp`, 128 Knoten / 512 GPUs):** Reine **Datenparallelität (`DP = 512`)** mit dem **Megatron Distributed Optimizer** (`--use-distributed-optimizer`). Die 36,3 GB großen FP32-Master-Gewichte und Adam-Zustände ($m, v$) werden gleichmäßig über alle `512` Ränge verteilt (**nur 0,07 GB/GPU**), während Gradient-ReduceScatter und Parameter-AllGather über Bucket-Overlap (`--overlap-grad-reduce --overlap-param-gather`) mit der Rückwärtsrechnung überlappt werden (`grad_accum = 2` Mikro-Schritte pro Optimizer-Update).
- **Stage 2 (`65.536 bp` & `131.072 bp`, 128 Knoten / 512 GPUs):** Hybride **2D-Parallelisierung (`CP = 4 × DP = 128`)**. Die **Context Parallelism (`CP = 4`, Ring-Attention)** wird strikt **knotenintern** über die 4 GPUs eines Booster-Knotens ausgeführt und nutzt ausschließlich die schnelle **NVLink-3.0-Verbindung (600 GB/s)**, sodass jede GPU nur `16.384` bzw. `32.768` Tokens im Speicher hält. Über das **InfiniBand-HDR200-Netzwerk** zwischen den 128 Knoten laufen weiterhin ausschließlich die kompakten Datenparallel-Kollektive (`grad_accum = 2`).

### Single-Node-Performance und Ressourcenauslastung
Jeder JUWELS-Booster-Knoten wird zu **100 % ausgelastet**:
- **GPUs:** `4 MPI/Slurm-Tasks pro Knoten` (`--ntasks-per-node=4 --gres=gpu:4`), strikt 1 Prozess pro A100-40GB-GPU. Durch FlashAttention-2, GQA (3:1), fusionierte RMSNorm/SwiGLU-Kernels und `CUDA_DEVICE_MAX_CONNECTIONS=1` erreichen vergleichbare 3B-Llama/Megatron-Konfigurationen auf einem einzelnen Knoten (4× A100 SXM4) **ca. 165–185 TFLOP/s pro GPU** (**53–59 % der theoretischen BF16-Spitzenleistung von 312 TFLOP/s**).
- **CPU-Kerne:** Alle **48 physischen Kerne** der beiden AMD-EPYC-7402-Prozessoren werden exakt zugewiesen (`4 Tasks × --cpus-per-task=12 = 48 Kerne`, `--threads-per-core=1`, `--cpu-bind=cores`), aufgeteilt auf 4 asynchrone DataLoader-Worker und `OMP_NUM_THREADS=4` pro GPU-Rang.
- **InfiniBand-HCAs:** Alle **4 HDR200-Adapter (4× 200 Gbit/s = 100 GB/s bidirektional)** pro Knoten werden aktiv für NCCL-Kollektive genutzt (`NCCL_SOCKET_IFNAME=ib0`).

---

## 4. Produktionsläufe, Jobgrößen und Skalierungsverhalten

### Geplante Produktionsläufe und Jobgrößen
- **Produktionsjobgröße:** **128 Knoten × 4 A100 = 512 GPUs** (`6.144` CPU-Kerne) in der Standard-Partition `booster` (keine `largebooster`-Sonderfreigabe erforderlich, wodurch sich Queue-Wartezeiten über Dezember/Januar deutlich verkürzen).
- **Laufzeiten & Slurm-Verkettung:** Alle Produktionsläufe nutzen die reguläre maximale Wandzeit von **24 Stunden pro Job**. Fünf Minuten vor Ablauf der Wandzeit fängt das Batch-Skript `SIGTERM` ab, sichert einen konsistenten verteilten Checkpoint (`--exit-signal-handler`) und reiht den Job automatisch via `scontrol requeue` wieder ein:
  - *Stage 1 (`8k`):* ~62,5 h Gesamtlaufzeit = **3 verkettete 24h-Jobs**
  - *Stage 2a (`64k`):* ~31,3 h Gesamtlaufzeit = **2 verkettete 24h-Jobs**
  - *Stage 2b (`128k`):* ~48,8 h Gesamtlaufzeit = **2–3 verkettete 24h-Jobs**

### Skalierungsverhalten und Effizienz bis 128 Knoten (512 GPUs)
Aufgrund des Verzichts auf knotenübergreifende Tensor- und Pipeline-Parallelität (`TP=1, PP=1`), `grad_accum = 2` (Kommunikation nur nach jedem zweiten Mikro-Schritt!) und der Beschränkung von `CP=4` auf NVLink innerhalb eines Knotens skaliert die Anwendung exzellent bis 128 Knoten:
- **Kommunikationsvolumen vs. Rechenzeit:** Pro Optimierungsschritt werden im Distributed Optimizer lediglich $2 \times 2 \times 3{,}02\text{B} \approx \mathbf{12{,}1\text{ GB}}$ pro Rang (ReduceScatter der BF16-Gradienten + AllGather der BF16-Gewichte) übertragen. Bei einer Schrittzeit auf 128 Knoten (`grad_accum=2`) von **~2,2–2,4 s** (Stage 1) bzw. **~11–35 s** (Stage 2a/2b) liegt die benötigte effektive Netzwerkbandbreite bei **< 5,5 GB/s** – weniger als **6 % der verfügbaren 100 GB/s InfiniBand-HDR200-Knotenbandbreite**, zudem durch `--overlap-grad-reduce` hinter dem zweiten Backward-Mikroschritt verborgen.
- **Skalierungseffizienz:** Von 1 Knoten (4 GPUs) über 16 und 64 Knoten bis auf die Zielgröße von **128 Knoten (512 GPUs)** liegt die parallele Skalierungseffizienz damit bei **ca. 92–96 %** (~155–170 TFLOP/s/GPU). Dies wird ab Tag 3 (`09.12.2026`) durch unseren 2-Knoten-NCCL-Test (`check_nccl_juwels.sbatch`) und eine kurze 16 $\rightarrow$ 64 $\rightarrow$ 128-Knoten-Messreihe direkt auf JUWELS dokumentiert.

---

## 5. Speicherbedarf (GPU-VRAM & Host-RAM)

- **GPU-Speicher (pro A100 40 GB HBM2e bei 128 Knoten):**
  - *Gewichte (BF16):* $6{,}05\text{ GB}$
  - *Gradienten-Puffer (BF16/Bucketed):* $\approx 6{,}05\text{ GB}$
  - *Sharded Optimizer States (FP32 Master + Adam $m,v = 36{,}3\text{ GB} / DP$):* **$0{,}07\text{ GB}$** (`DP=512` in Stage 1) bzw. **$0{,}28\text{ GB}$** (`DP=128` in Stage 2)
  - *Aktivierungen (`MBS=1`, FlashAttention-2):* **~9–11 GB** in Stage 1 (`8k`, selektive Rekomputation) bzw. **~12–15 GB** in Stage 2 (`128k` bei `CP=4` = `32k` Tokens/GPU, `--recompute-granularity full`)
  - *Gesamt-VRAM pro GPU:* **~22–25 GB / 40 GB** (Stage 1) bzw. **~27–31 GB / 40 GB** (Stage 2, inkl. NCCL-Puffer) – komfortable Sicherheitsreserve auf 40-GB-Karten ohne OOM-Risiko.
- **Host-Arbeitsspeicher (pro Knoten mit 512 GB DDR4):**
  - Read-only `mmap`-Zugriff auf die `.bin`/`.idx`-Shards plus asynchroner Checkpoint-Schreibpuffer (`< 2 GB` pro Knoten bei `torch_dist` über 128 Knoten) belegen insgesamt nur **ca. 40–65 GB von 512 GB RAM pro Knoten** (~10 %).

---

## 6. Datenmanagement & I/O-Strategie

### I/O-Verhalten und I/O-Strategie (Lustre-/GPFS-schonend)
Unsere Pipeline vermeidet **Metadaten-Lastspitzen (Small-File-Storms) auf den parallelen JSC-Dateisystemen vollständig**:
1. **Keine Einzeldatei-Zugriffe im Training:** Millionen einzelner FASTA-/Contig-Dateien werden niemals von den GPU-Knoten geöffnet. In den ersten 2 Vorbereitungstagen (`07.–08.12.2026`) konvertiert das Rust-Tool `meta-evo-prep --keep-shards` alle Sequenzen offline in wenige große, größenbalancierte Binär-Shards (**je ~10–50 GB**, `uint8` = exakt **1 Byte pro Basenpaar**) samt kompakten `.idx`-Offset-Tabellen.
2. **Memory-Mapped Streaming (`MMapIndexedDataset`):** Während des Trainings greifen die 512 Ränge lesend per `mmap` auf diese wenigen großen `.bin`-Dateien zu; Shuffle-Indizes werden einmalig zentral unter `--data-cache-path` abgelegt. Die laufende Leserate über alle 128 Knoten beträgt insgesamt nur **~3,7 MB/s** (`8,39 Mbp` pro ~2,25 s Schritt) und belastet `/p/scratch` praktisch nicht.
3. **Nicht-blockierendes, rotiertes Checkpointing:** Checkpoints (~40 GiB gesamt inkl. Optimizer-States) werden alle 500 Schritte (~18–20 Min.) im parallelen **`torch_dist`-Format mit `--async-save`** im Hintergrund geschrieben, sodass die GPUs ohne Wartepause weiterrechnen. Am Ende jedes 24h-Slurm-Slots rotiert `manage_checkpoints.py` alte Zwischenstände automatisch (`keep_last=3` + Milestones alle 5.000 Schritte), was Inode-Zahl und Speicherverbrauch strikt begrenzt.

### Datentransfer zum und vom JUWELS-System
- **Transfer zum System (Inbound in Tag 1–2, `07.–08.12.2026`):** Einmaliger Upload komprimierter öffentlicher Metagenom-Assemblies, MAG-Kataloge (GTDB, Marine/Soil/Gut-Metagenome, IMG/VR-Bakteriophagen) sowie der NCBI-RefSeq-Referenzdatenbank über die dedizierten JSC-Datamover-/Login-Knoten (`rsync`/Globus/HTTPS) im Umfang von **ca. 1,5–3,0 TB (`.fna.gz` komprimiert)**. Mit ~200–500 MB/s Transferrate auf den JSC-Datamovern ist der Transfer innerhalb weniger Stunden am ersten Vorbereitungstag abgeschlossen; das anschließende Rust-Streaming erzeugt daraus am zweiten Vorbereitungstag **ca. 1,2–1,5 TB** binäre `.bin`/`.idx`-Trainings-Shards.
- **Transfer vom System (Outbound Ende Januar 2027):** Lediglich die fertig exportierten BF16-Modellgewichte (`model.safetensors`, **~6,04 GB pro Modellstufe**, gesamt **< 30 GB**) sowie kompakte Evaluations-CSVs und TensorBoard-Logs (**< 5 GB**) werden zurück ans HZI transferiert.

### Wird Web-Scraping benötigt?
- **Nein.** Es findet keinerlei Web-Scraping statt. Die Compute-Knoten arbeiten vollständig offline; alle Roh- und Referenzdaten stammen aus regulären wissenschaftlichen Bulk-Archiven (NCBI RefSeq / ENA / GTDB) und werden einmalig vorab über die vorgesehenen Transferknoten bezogen.

### Speicherplatzanforderungen nach Dateisystem

| Dateisystem | Beantragtes Kontingent | Verwendungszweck & Lebenszyklus (`07.12.2026 – 31.01.2027`) |
| :--- | ---: | :--- |
| **`$HOME`** | **< 5 GB** | Nur Quellcode & Job-Skripte (Apptainer-, Triton- und Torch-Caches sind auf Projekt/Scratch umgeleitet) |
| **`/p/project`** | **500 GB** | Permanent: NGC-Apptainer-Image (~15 GB), Ausschluss-Index `.kidx` (< 1 GB), archivierte Milestone-Checkpoints (~5 × 40 GiB $\approx$ 200 GB), exportierte BF16-Modelle (~30 GB) & Evaluationsberichte |
| **`/p/scratch`** *(bzw. `/p/largedata` für Rohdaten)* | **5,0 TB** | Temporär für das 56-Tage-Projektfenster (weit unterhalb der 90-Tage-Purge-Frist): Aktive `.bin`/`.idx`-Shards für 8k/64k/128k (~1,5 TB), rotierende letzte 3 `torch_dist`-Checkpoints (~130 GB), temporäres Staging komprimierter `.fna.gz`-Archive an Tag 1–2 (~2,5–3,0 TB, wird unmittelbar nach Binarisierung gelöscht) |
