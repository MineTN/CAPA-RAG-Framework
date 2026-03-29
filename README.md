# MNCapa RAG Framework

> **Local RAG System for Quality Records — CAPA, NCR, 8D, and More**  
> Discover hidden patterns, recurring root causes, and cross-department connections in your quality records using natural language queries — all data stays on your local machine.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Requirements](#requirements)
- [Installation](#installation)
- [Modules](#modules)
  - [Module 1 — MNCapa Config](#module-1--mncapa-config)
  - [Module 2 — MNCapa Embed](#module-2--mncapa-embed)
  - [Module 3 — MNCapa Query](#module-3--mncapa-query)
- [Data Source Flexibility](#data-source-flexibility)
- [Embedding Model Selection](#embedding-model-selection)
- [LLM Selection](#llm-selection)
- [Example Workflow](#example-workflow)
- [FAQ](#faq)
- [Contributing and License](#contributing-and-license)

---

## Overview

Most organizations operating under ISO 9001, ISO 14001, ISO 45001, ISO 13485, or similar management system standards are relatively effective at documenting corrective and preventive actions, nonconformity reports (NCRs), 8D reports, deviation records, and related quality records. The real challenge is not collection — it is finding meaningful connections across these records. Traditional keyword search cannot bridge the gap between records that describe the same problem in different words.

**MNCapa RAG Framework** addresses this with a semantic approach:

| Problem | Solution |
|---|---|
| "Calibration failure" and "measurement drift" describe the same issue in different words | Semantic vector search |
| Related records across departments cannot be linked | Cross-pattern analysis |
| Quality data cannot be sent to the cloud | Fully local processing |
| Non-data-science engineers cannot use the system | GUI-based, no coding required |

### Key Features

- **Hybrid Retrieval** — Dense vector search + BM25 keyword search, combining the strengths of both
- **MMR Re-ranking** — Maximal Marginal Relevance for results that are both relevant and diverse
- **Field-Aware Querying** — Targeted queries such as "search for contamination in problem_description"
- **Metadata Filtering** — Filter by status, department, risk priority, recurring issue flag, and more
- **Local LLM Integration** — Works with LM Studio or any OpenAI-compatible local server
- **Multilingual Support** — Default model handles all languages without additional configuration

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     MNCapa RAG Framework                        │
│                                                                 │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────────┐  │
│  │  MNCapa      │    │  MNCapa      │    │  MNCapa          │  │
│  │  Config      │───▶│  Embed       │───▶│  Query           │  │
│  │  (Module 1)  │    │  (Module 2)  │    │  (Module 3)      │  │
│  └──────────────┘    └──────────────┘    └──────────────────┘  │
│        │                   │                     │              │
│   capa_config.json    ChromaDB              LM Studio /        │
│   (field mapping)     (vector DB)           Local LLM          │
└─────────────────────────────────────────────────────────────────┘

Data Flow:
Quality Records (Excel export)
        │
        ▼
  [Module 1] Column mapping → capa_config.json
        │
        ▼
  [Module 2] Row → Embedding → ChromaDB
        │
        ▼
  [Module 3] Natural language query → Hybrid retrieval → MMR → LLM analysis
```

---

## Requirements

### System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| RAM | 8 GB | 16 GB+ |
| Disk | 10 GB | 30 GB+ |
| Python | 3.9+ | 3.11+ |
| OS | Windows 10 / macOS 12 / Ubuntu 20.04 | — |

### Python Dependencies

```bash
pip install chromadb
pip install llama-index
pip install llama-index-embeddings-huggingface
pip install llama-index-vector-stores-chroma
pip install llama-index-retrievers-bm25
pip install huggingface-hub
pip install pandas openpyxl
pip install requests numpy
```

One-line install:

```bash
pip install chromadb llama-index llama-index-embeddings-huggingface \
            llama-index-vector-stores-chroma llama-index-retrievers-bm25 \
            huggingface-hub pandas openpyxl requests numpy
```

### LM Studio

Download [LM Studio](https://lmstudio.ai/) and load a model for local LLM analysis. The system also works with any OpenAI-compatible local inference server.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/MineTN/capa-rag-framework.git
cd capa-rag-framework

# Install dependencies
pip install -r requirements.txt

# Create working directories (optional — created automatically if missing)
mkdir models chroma_db
```

### Downloading the Embedding Model

**Option 1 — Via MNCapa Embed GUI (recommended):**  
Launch Module 2 → click **🆕 Download New Model** → enter the model name → Download.

**Option 2 — Python:**

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="intfloat/multilingual-e5-large",
    local_dir="./models/intfloat-multilingual-e5-large",
    local_dir_use_symlinks=False
)
```

**Option 3 — CLI:**

```bash
huggingface-cli download intfloat/multilingual-e5-large \
    --local-dir ./models/intfloat-multilingual-e5-large
```

---

## Modules

### Module 1 — MNCapa Config

**File:** `MNCapa_Config.py`  
**Purpose:** Reads Excel column headers and generates the JSON configuration file that drives the rest of the system.

#### Launch

```bash
python MNCapa_Config.py
```

#### Step-by-Step Usage

**1. Select a File**

Click **📁 Select File** and open the Excel file containing your quality records.

> 💡 Records stored in a QMS or ERP? No problem. Export to Excel from any platform — this tool works with that exported file. See [Data Source Flexibility](#data-source-flexibility) for details.

**2. Configure Fields**

For each column, specify:

| Field | Description |
|---|---|
| **DB Field** | Database field name (auto-suggested, editable) |
| **Type** | `string`, `text`, `integer`, `float`, `date`, `json` |
| **Required** | Must this field be populated? (max 24 fields) |
| **Vector** | Should this field be used for semantic search? (max 3 fields) |
| **Description** | Optional documentation of what the field contains |

**Recommended vector target selection:**

Choose the 3 fields that carry the most semantic content — typically:
- Problem description
- Root cause analysis
- Corrective / preventive action

**3. Generate JSON**

Click **💾 Generate JSON** and save `capa_config.json`. This file is used by both Module 2 and Module 3.

#### Example capa_config.json

```json
{
  "capa_format": {
    "CAPA ID": {
      "db_field": "capa_id",
      "required": true,
      "type": "string",
      "description": "Unique record identifier"
    },
    "Problem Description": {
      "db_field": "problem_description",
      "required": true,
      "type": "text",
      "description": "Detailed description of the quality problem",
      "vector_target": true
    },
    "Root Cause": {
      "db_field": "root_cause",
      "required": false,
      "type": "text",
      "description": "Root cause analysis result",
      "vector_target": true
    },
    "Corrective Action": {
      "db_field": "corrective_action",
      "required": false,
      "type": "text",
      "description": "Corrective action taken",
      "vector_target": true
    },
    "Status": {
      "db_field": "capa_status",
      "required": true,
      "type": "string",
      "description": "Open, Closed, In Progress"
    },
    "Department": {
      "db_field": "department",
      "required": false,
      "type": "string",
      "description": "Responsible department"
    },
    "Risk Priority": {
      "db_field": "risk_priority_number",
      "required": false,
      "type": "integer",
      "description": "Risk Priority Number (RPN)"
    }
  },
  "vector_targets": [
    "problem_description",
    "root_cause",
    "corrective_action"
  ],
  "database_settings": {
    "capa_prefix": "capa_",
    "doc_prefix": "doc_",
    "collection_suffix": "_collection"
  }
}
```

---

### Module 2 — MNCapa Embed

**File:** `MNCapa_Embed.py`  
**Purpose:** Converts quality records (CAPA, NCR, 8D, deviation reports, or any structured quality documentation) into vector embeddings and stores them in ChromaDB.

#### Launch

```bash
python MNCapa_Embed.py
```

#### Step-by-Step Usage

**1. Configure Settings**

| Setting | Description | Default |
|---|---|---|
| ChromaDB Path | Folder where the vector database will be saved | `./chroma_db` |
| Embedding Model Path | Folder containing the downloaded model | `./models` |
| Collection Name | ChromaDB collection name | `rag_collection` |
| Chunk Size | Text chunk size (not used for Excel records) | 1024 |
| Chunk Overlap | Overlap between chunks (not used for Excel records) | 200 |

**2. Select Document Type**

- **CAPA / NCR / 8D:** Processes Excel rows using the `capa_config.json` field mapping. Each row becomes a separate quality record.
- **Standard Doc:** For general documents (PDF, Word, TXT, etc.). Each file is split into chunks.

**3. Specify the Config File**

Enter the path to `capa_config.json` and click **🔄 Reload Config**.

**4. Add Files or a Folder**

- Click **📄 Add File** to add individual files
- Click **📁 Add Folder** to scan an entire directory

Supported formats: `.xlsx`, `.xls`, `.txt`, `.docx`, `.doc`, `.md`, `.rtf`, `.html`, `.pdf`

**5. Start Embedding**

Click **🚀 Start Embedding**. When complete, a timestamped subdirectory is created inside your ChromaDB folder:

```
chroma_db/
└── multilingual-e5-large-20250219_143022/
    ├── chroma.sqlite3
    └── capa_rag_collection_20250219_143022_collection/
```

#### Downloading a New Model

You can download any HuggingFace model directly from the GUI:

1. Click **🆕 Download New Model**
2. Enter the model name (e.g., `intfloat/multilingual-e5-large`)
3. Choose the destination folder
4. Click **Download** — the Embedding Model Path updates automatically when done

---

### Module 3 — MNCapa Query

**File:** `MNCapa_Query.py`  
**Purpose:** Connects to ChromaDB, retrieves the most relevant quality records using hybrid retrieval and MMR, and generates structured analysis with a local LLM.

#### Launch

Start LM Studio, load a model, and start the server. Then:

```bash
python MNCapa_Query.py
```

#### Step-by-Step Usage

**1. Configure System Settings**

| Setting | Description |
|---|---|
| ChromaDB Path | The `chroma_db` folder created by Module 2 |
| Embedding Model | Must be the same model used in Module 2 (critical!) |
| Select DB | Choose a ChromaDB subdirectory |
| Collection | Select the relevant collection |
| LM Studio URL | Local server address (default: `http://127.0.0.1:1234`) |
| LLM Model | Click **🔄 Refresh Models** to fetch from LM Studio automatically |

**2. Choose Retrieval Mode**

| Mode | When to Use |
|---|---|
| **⚡ Dense** | General semantic queries |
| **🔤 BM25** | Specific keywords, part numbers, codes |
| **🎯 Hybrid** | Best results in most cases (recommended) |

Use the BM25 weight slider to adjust the Dense/BM25 balance (default: 0.3).

**3. Apply Filters (Optional)**

| Filter | Description |
|---|---|
| Status | Open / Closed / In Progress |
| Dept | Department name |
| Min Risk | Minimum risk priority number |
| Prob. Cat | Problem category |
| Repeated | Recurring issue only |
| Max Age | Maximum record age in days |

**4. Write a Query**

```
Find supplier-related contamination issues

Records with equipment wear as root cause

Open calibration-related records in Department B
```

Field-targeted queries:

```
search for "cleaning procedure" in root_cause

surface finish defect in problem_description field
```

**5. Run the Search**

Click **🚀 Start Search**. The system will:

1. Parse your query (field detection)
2. Retrieve candidates via Dense and/or BM25
3. Apply metadata filters
4. Select diverse, relevant results with MMR
5. Generate LLM analysis for the first record

**6. Explore Further Contexts**

Click **➡️ Next Context** to get a separate analysis for each retrieved record.

#### Analysis Output Format

The LLM responds in this structure:

```
📋 Summary — 2-3 sentences focused on the queried field
🔍 Root Cause Analysis
⚠️ Risk Assessment
✅ Corrective Actions
🔄 Similar Records
💡 Recommendations
```

---

## Data Source Flexibility

MNCapa does not require quality data to be stored in Excel. Whatever system your records live in, you can integrate them:

| Source System | Export Method |
|---|---|
| SAP, Oracle, Dynamics | Export to Excel via reporting module |
| MasterControl, Veeva Vault | Built-in Excel / CSV export |
| Qualio, Greenlight Guru | Export menu → XLSX |
| SharePoint Lists | Power Automate or manual export |
| Custom databases | SQL query → pandas → Excel |
| Existing Excel files | Direct use |

The system supports different **record types** — not just CAPA:

| Record Type | Description |
|---|---|
| CAPA | Corrective and Preventive Action |
| NCR | Nonconformity Report |
| 8D | Eight Disciplines Problem Solving |
| Deviation | Process deviation records |
| Audit Finding | Internal / external audit findings |
| Complaint | Customer complaints |

**General rule:** If your system can export to Excel and your records are row-based (one row = one record), MNCapa will work with them.

---

## Embedding Model Selection

Default model: **`intfloat/multilingual-e5-large`**

This model delivers strong semantic understanding for quality records in any language — English, Turkish, German, Japanese, and more — with no additional configuration required.

| Model | Size | Speed | Notes |
|---|---|---|---|
| **intfloat/multilingual-e5-large** | 2.2 GB | Slow | **Default — multilingual, high quality** |
| all-mpnet-base-v2 | 420 MB | Medium | English only, good semantic quality |
| BAAI/bge-large-en-v1.5 | 1.3 GB | Slow | English only, high accuracy |
| nomic-embed-text-v1.5 | 550 MB | Medium | Good for long texts |
| paraphrase-multilingual-MiniLM-L12-v2 | 470 MB | Fast | Lightweight multilingual alternative |

> ⚠️ **Critical:** Use the **same model** in both Module 2 (Embed) and Module 3 (Query). Mismatched models produce meaningless results.

---

## LLM Selection

Analysis quality depends on the LLM used for generation. Since quality records (CAPA, NCR, 8D) are relatively short, domain-specific texts, smaller models perform adequately for most tasks.

| Model | RAM | Quality | Notes |
|---|---|---|---|
| Gemma 3n E4B | 4–6 GB | Good | Fast on CPU |
| Llama 3.1 8B | 6–8 GB | Very Good | Strong reasoning |
| Mistral 7B v0.3 | 6–8 GB | Very Good | Good at structured output |
| Qwen 2.5 14B | 10–14 GB | Excellent | Best mid-range option |
| Llama 3.3 70B (Q4) | 40+ GB | Excellent | Near cloud-LLM quality |

Cloud LLMs can also be used: the system communicates via the OpenAI-compatible API format, so any provider exposing this API works as a backend. Consider your data privacy requirements before sending records to an external service.

---

## Example Workflow

The steps below take you from zero to your first analysis.

### Prerequisites

- Quality records in Excel format (CAPA, NCR, or 8D — e.g., `quality_records.xlsx`)
- LM Studio installed with a model loaded
- Embedding model downloaded (`./models/intfloat-multilingual-e5-large`)

### Step 1 — Generate Configuration

```bash
python MNCapa_Config.py
```

1. Open `quality_records.xlsx`
2. Map your columns:
   - "Problem Description" → `problem_description` | type: `text` | vector: ✅
   - "Root Cause" → `root_cause` | type: `text` | vector: ✅
   - "Corrective Action" → `corrective_action` | type: `text` | vector: ✅
   - "Record ID" → `capa_id` | type: `string` | required: ✅
   - "Status" → `capa_status` | type: `string` | required: ✅
   - "Department" → `department` | type: `string`
3. Generate JSON → save as `capa_config.json`

### Step 2 — Generate Embeddings

```bash
python MNCapa_Embed.py
```

1. ChromaDB Path: `./chroma_db`
2. Embedding Model Path: `./models/intfloat-multilingual-e5-large`
3. Config: `capa_config.json`
4. Document Type: **CAPA / NCR / 8D**
5. Add `quality_records.xlsx`
6. Click 🚀 Start Embedding

A new timestamped folder is created inside `chroma_db/` when complete.

### Step 3 — Query

```bash
# Start LM Studio first
python MNCapa_Query.py
```

1. Select the ChromaDB path and collection
2. Set the embedding model (same as Step 2)
3. LM Studio URL: `http://127.0.0.1:1234`
4. Refresh models
5. Retrieval Mode: **Hybrid**
6. Run queries:

```
Find recurring root causes related to equipment maintenance

Are the contamination issues in Department A similar to those in Department B?

Which supplier-related records were closed in the last 2 years, and were the corrective actions effective?
```

---

## FAQ

**Q: My quality records are in a QMS, not Excel. What should I do?**

Use your QMS's export feature to export records to Excel. The system treats Excel as a standard interchange format — the original source or record type does not matter.

**Q: I have NCR or 8D records. Are they compatible with this system?**

Fully compatible. The system works with any structured quality record that can be exported to Excel as rows. Use your own field names when configuring (e.g., `ncr_id`, `8d_d4_root_cause`). The "CAPA" label in the interface refers to the structured record processing mode, not a restriction to CAPA-type documents specifically.

**Q: What happens if I use different models for embedding and querying?**

Results will be meaningless. The exact same embedding model must be used in both Module 2 and Module 3.

**Q: BM25 mode shows a "docstore empty" error.**

BM25 requires a LlamaIndex docstore. If the index was not persisted during embedding, use Dense or Hybrid mode instead — in Hybrid mode, the system automatically falls back to Dense if the BM25 docstore is unavailable.

**Q: I have a large dataset (10,000+ records). Will the system be slow?**

Embedding is a one-time cost. At query time, ChromaDB and MMR are fast even on large collections. You can increase batch size and thread count in the Embed module to speed up the initial embedding run.

**Q: My records are written in a language other than English. Which model should I use?**

The default model `intfloat/multilingual-e5-large` handles all languages natively — no configuration change needed. If you process only English records and need a lighter model, `all-mpnet-base-v2` is a good alternative.

**Q: LLM analysis quality is not good enough.**

Try a larger local model (Qwen 2.5 14B or Llama 3.3 70B). If hardware is not a constraint and data privacy allows, a cloud LLM via the OpenAI-compatible API endpoint can also be used.

---

## License

This project is distributed under the MIT License.

---

*MNCapa RAG Framework*
