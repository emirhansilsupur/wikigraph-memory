# WikiGraph — Source-Grounded Temporal Memory Engine

> **Durum:** Teknik Mimari Sözleşme (v1.0)  
> **Kapsam:** Çekirdek veri modeli, bi-temporal semantik, çıkarım ve çelişki yaşam döngüsü, kaynak otoritesi, MCP API sözleşmesi ve değerlendirme (evaluation) stratejisi.  
> **İlke:** Kodlama başladıktan sonra eklenecek her yeni özellik ve değişiklik bu sözleşmedeki değişmez garantilere (invariants) göre değerlendirilir.

---

## 0. Temel İddia ve Kapsam

**Temel İddia:**  
Bir LLM ajanının öğrendiği her bilgiyi kanıtına/kaynağına bağlayan, gerçek dünya ve sistem zamanı ekseninde değişimini takip eden, çelişkileri bağlamına göre tespit edip yöneten ve farklı ajanların güvenilir biçimde kullanabileceği kalıcı bilgi altyapısı.

### v1 Hedef Alanı (Domain)
- **Birincil kullanım alanı:** Yazılım mühendisliği projeleri.
- **Birincil kaynak türleri:** ADR (Architecture Decision Records), `README` / tasarım dokümanları, kod dokümantasyonu / spesifikasyonlar, toplantı notları ve ajan gözlem notları.
- **Neden yazılım projeleri?** Teknik kararların (veritabanı seçimi, mimari geçişler, API kontratları, teslim tarihleri, sahiplik) zaman içindeki evrimi net, çelişkiler somut ve değerlendirme senaryoları doğrudan ölçülebilirdir.

### v1 Kapsam Dışı (Non-Goals)
- Ayrı bir graf veritabanı sunucusu (Neo4j vb.) kurulumu — ilk sürüm tamamen yerel ve sıfır-kurulum (SQLite + NetworkX) çalışır.
- Çekirdek doğrulanmadan önce görsel Graf UI veya Markdown Wiki üretimine öncelik vermek.
- Ajanların denetimsiz biçimde bellekteki birincil gerçekleri silmesi veya ezmesi.

---

## 1. Mimari İlkeler ve Değişmez Garantiler (Invariants)

Sistemin güvenilirliği aşağıdaki 7 tavizsiz kurala dayanır:

| ID | Garanti | Teknik Kural |
|---|---|---|
| **INV-1** | **Kanıtsız İddia Yoktur (Provenance Mandate)** | `claims` tablosundaki her `direct` kayıt en az bir `evidence_spans` kaydına, her `inferred` kayıt en az bir kanıtlanmış `claim` veya kanıt kümesine `DERIVED_FROM` ile bağlıdır. Doğrulanmamış girdiler `claims` yerine `observations` tablosunda tutulur. |
| **INV-2** | **Gerçek Bi-Temporal Bütünlük** | Her iddia durumu iki zaman ekseninde saklanır: *Valid Time* (gerçek dünyada ne zaman geçerliydi?) ve *Transaction/System Time* (sistem bunu ne zaman biliyordu?). Durum güncellemeleri mevcut satırı ezmez; eski `claim_versions` kaydının `system_until` alanını kapatıp yeni sürüm açar. |
| **INV-3** | **Tarih Uydurulmaz (No Invented Dates)** | Belirsiz tarih ifadeleri (örn. `"2026 Q1"`) tek bir sahte güne indirgenmez; `[normalized_start, normalized_end)` aralığı ve `precision` ile saklanır. `source_created_at`, otomatik olarak `valid_from` kabul edilmez. |
| **INV-4** | **Kapsamlı Epistemik Hijyen** | Kardinalite ve çelişki analizi daima `(namespace_id, subject_entity_id, predicate, canonical_qualifiers)` anahtarı üzerinde yapılır. Kaynak otoritesi global değil, `(namespace_id, domain_category)` kapsamındadır. |
| **INV-5** | **Kontrollü Maskeleme (Redaction & Tombstone)** | Mantıksal geçmiş korunur; ancak PII, gizli anahtar veya hatalı yükleme durumları için fiziksel içerik maskeleme ve `tombstoned` durum geçişi desteklenir. Bu işlem yalnızca admin/CLI yetkisindedir. |
| **INV-6** | **Tek Doğruluk Kaynağı (Single Source of Truth)** | SQLite çekirdeği tek doğruluk kaynağıdır. Markdown Wiki (Faz 3) ve Graf/Timeline UI (Faz 4) bu çekirdekten üretilen türetilmiş görünümlerdir (Materialized Views). |
| **INV-7** | **Çoklu Ajan Güvenliği** | Ajanlar MCP üzerinden çelişki çözümü *önerebilir* (`propose_resolution`), ancak varsayılan olarak tek başına *uygulayamaz* (`apply_resolution` onay politikasına tabidir). Ajan notları birincil dokümanları otomatik ezemez. |

---

## 2. Katmanlı Sistem Mimarisi

```text
┌────────────────────────────────────────────────────────────────────────────┐
│ [Katman 1] Immutable Source Layer                                          │
│   ADR · README · Code Docs · Meeting Notes · Agent Notes                   │
│   • İçerik hash (SHA-256) • Sürüm takibi • Karakter/satır ofsetli parçalar │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ [Katman 2] Evidence & Extraction Engine                                    │
│   • Provider-Independent LLM Adapter (Adapter #1: OpenAI-Compatible)       │
│   • Structured Extraction • Deterministic Verbatim Quote Verifier          │
│   • Entity Resolution (Alias + Hybrid Retrieval + Disambiguation)          │
│   • Fuzzy Temporal Normalizer • Scoped Contradiction Classifier            │
└─────────────────────────────────────┬──────────────────────────────────────┘
                                      │
                                      ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ [Katman 3] Temporal Epistemic Core (Single Source of Truth)                │
│   • Entities & Aliases   • Observations (Unverified Staging)               │
│   • Claims & Bi-Temporal Claim Versions (valid_* / system_*)               │
│   • Evidence Spans       • Predicate Registry & Scoped Authority Rules     │
│   • Semantic Relations   • Conflict Tickets & Append-Only Audit Events     │
│   Storage: SQLite + FTS5 + sqlite-vec + NetworkX (in-memory graph ops)     │
└──────────────────┬───────────────────────────────────┬─────────────────────┘
                   │                                   │
                   ▼                                   ▼
┌─────────────────────────────────────┐ ┌────────────────────────────────────┐
│ [Katman 4A] Agent Interface         │ │ [Katman 4B] Human Projections      │
│ • MCP Server (FastMCP)              │ │ • Compiled Markdown Wiki (Faz 3)   │
│ • Python SDK                        │ │ • Graph & Time-Travel UI (Faz 4)   │
│ • Namespace & Permission Guards     │ │ • Contradiction Inbox (Faz 4)      │
└─────────────────────────────────────┘ └────────────────────────────────────┘
```

### Sabitlenen Teknoloji Yığını (v1)

| Bileşen | Karar | Gerekçe |
|---|---|---|
| **Dil & Paketleme** | Python 3.12+, `uv`, `pydantic` v2 | Güçlü şema doğrulama, hızlı geliştirme ve kolay dağıtım |
| **Kalıcı Depolama** | SQLite (WAL mode) + `FTS5` + `sqlite-vec` | Sıfır kurulum, ACID işlemler, hibrit (BM25 + vektör + yapısal) sorgulama |
| **Graf İşlemleri** | NetworkX (SQLite'tan yüklenen türetilmiş graf) | İkinci doğruluk kaynağı yaratmadan komşuluk, yol ve etki analizi |
| **LLM Soyutlaması** | Provider-independent `LLMProvider` protokolü | Çekirdek kod sağlayıcıdan bağımsız kalır |
| **İlk LLM Adaptörü** | Tek OpenAI-compatible adaptör (structured outputs) | Tek adaptörle OpenAI / uyumlu uç noktalar; Ollama ve yerel modeller sonraki aşamada |
| **Ajan Protokolü** | Resmi Python `mcp` SDK (`FastMCP`) | Claude Code, Cursor ve yerel ajanlarla standart entegrasyon |
| **İnsan Arayüzü** | Markdown Wiki (Faz 3), FastAPI + Web Graph UI (Faz 4) | Çekirdek kanıtlandıktan sonra inşa edilecek türetilmiş katmanlar |

---

## 3. Veri Modeli ve SQLite Şema Sözleşmesi

### Temel Tasarım Kararları
1. **`evidence_spans`, `sources`'a değil `source_versions`'a bağlanır.** Doküman güncellendiğinde eski sürümün ofset ve alıntıları bozulmaz.
2. **`claims` değişmez iddia kimliğini, `claim_versions` ise bi-temporal yaşam durumunu tutar.** Böylece `query_as_of(valid_at, known_at)` event replay gerektirmeden doğrudan SQL ile çalışır.
3. **`claim_relations` anlamsal grafı, `conflicts` + `conflict_claims` ise 2 veya daha fazla iddiayı kapsayabilen çelişki çözüm iş akışını (triage) yönetir.**
4. **`observations` doğrulanmamış veya ajan kaynaklı ham notları ayrı tutar;** yüksek güvenilirlikli `claims` kümesini kirletmez.

### SQLite DDL Taslağı

```sql
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

-- 1. İzolasyon kapsamları
CREATE TABLE namespaces (
    id              TEXT PRIMARY KEY,
    slug            TEXT NOT NULL UNIQUE,
    name            TEXT NOT NULL,
    config_json     TEXT NOT NULL DEFAULT '{}',
    created_at      TEXT NOT NULL
);

-- 2. Mantıksal kaynaklar
CREATE TABLE sources (
    id                TEXT PRIMARY KEY,
    namespace_id      TEXT NOT NULL REFERENCES namespaces(id),
    uri               TEXT NOT NULL,              -- örn. git://repo/docs/adr/004.md
    title             TEXT NOT NULL,
    source_type       TEXT NOT NULL,              -- accepted_adr | rfc_draft | code_doc | readme | meeting_note | agent_note
    domain_category   TEXT NOT NULL DEFAULT 'general', -- architecture_decision | runtime_behavior | project_schedule | general
    writer_agent_id   TEXT,                       -- ajan tarafından üretildiyse kimliği
    status            TEXT NOT NULL DEFAULT 'active'
                      CHECK (status IN ('active', 'redacted', 'tombstoned')),
    created_at        TEXT NOT NULL,
    UNIQUE (namespace_id, uri)
);

-- 3. Değişmez kaynak sürümleri
CREATE TABLE source_versions (
    id                TEXT PRIMARY KEY,
    source_id         TEXT NOT NULL REFERENCES sources(id),
    version_no        INTEGER NOT NULL,
    content_hash      TEXT NOT NULL,              -- SHA-256
    raw_content       TEXT,                       -- redact edildiğinde NULL veya maskeli metin
    metadata_json     TEXT NOT NULL DEFAULT '{}',
    source_created_at TEXT,                       -- kaynağın kendi oluşturulma/commit tarihi (ISO-8601)
    recorded_at       TEXT NOT NULL,              -- sisteme alındığı an (transaction time)
    is_redacted       INTEGER NOT NULL DEFAULT 0 CHECK (is_redacted IN (0, 1)),
    redaction_reason  TEXT,
    redacted_at       TEXT,
    UNIQUE (source_id, version_no),
    UNIQUE (source_id, content_hash)
);

-- 4. Kaynak sürümüne bağlı birebir kanıt parçaları
CREATE TABLE evidence_spans (
    id                TEXT PRIMARY KEY,
    source_version_id TEXT NOT NULL REFERENCES source_versions(id),
    char_start        INTEGER NOT NULL,
    char_end          INTEGER NOT NULL,
    line_start        INTEGER,
    line_end          INTEGER,
    excerpt           TEXT NOT NULL,              -- redact edildiğinde '[REDACTED]'
    excerpt_hash      TEXT NOT NULL,
    is_redacted       INTEGER NOT NULL DEFAULT 0 CHECK (is_redacted IN (0, 1)),
    recorded_at       TEXT NOT NULL,
    CHECK (char_end >= char_start)
);

-- 5. Kanonik varlıklar
CREATE TABLE entities (
    id                    TEXT PRIMARY KEY,
    namespace_id          TEXT NOT NULL REFERENCES namespaces(id),
    canonical_name        TEXT NOT NULL,
    entity_type           TEXT NOT NULL,          -- project | service | technology | person | component | concept | document
    description           TEXT NOT NULL DEFAULT '',
    merged_into_entity_id TEXT REFERENCES entities(id),
    created_at            TEXT NOT NULL,
    updated_at            TEXT NOT NULL
);

-- 6. Varlık takma adları (Entity Resolution)
CREATE TABLE entity_aliases (
    id                TEXT PRIMARY KEY,
    namespace_id      TEXT NOT NULL REFERENCES namespaces(id),
    entity_id         TEXT NOT NULL REFERENCES entities(id),
    alias             TEXT NOT NULL,
    normalized_alias  TEXT NOT NULL,              -- lowercase, trimmed, punctuation-normalized
    alias_type        TEXT NOT NULL DEFAULT 'mention', -- exact | acronym | email | handle | mention
    confidence        REAL NOT NULL DEFAULT 1.0,
    source_version_id TEXT REFERENCES source_versions(id),
    UNIQUE (namespace_id, entity_id, normalized_alias)
);

-- 7. Predicate Registry (Kapsamlı kardinalite ve şema kayıt defteri)
CREATE TABLE predicate_registry (
    id                  TEXT PRIMARY KEY,
    namespace_id        TEXT REFERENCES namespaces(id), -- NULL = global varsayılan
    predicate           TEXT NOT NULL,
    cardinality         TEXT NOT NULL CHECK (cardinality IN ('single', 'multi')),
    domain_category     TEXT NOT NULL DEFAULT 'general',
    value_type          TEXT NOT NULL DEFAULT 'any' CHECK (value_type IN ('entity', 'literal', 'any')),
    qualifier_keys_json TEXT NOT NULL DEFAULT '[]',     -- kardinalite kapsamını ayıran niteleyici anahtarlar
    description         TEXT NOT NULL DEFAULT '',
    is_builtin          INTEGER NOT NULL DEFAULT 0,
    UNIQUE (namespace_id, predicate)
);

-- 8. Doğrulanmamış / Ajan gözlem katmanı
CREATE TABLE observations (
    id                  TEXT PRIMARY KEY,
    namespace_id        TEXT NOT NULL REFERENCES namespaces(id),
    source_version_id   TEXT REFERENCES source_versions(id),
    writer_agent_id     TEXT,
    subject_text        TEXT NOT NULL,
    subject_entity_id   TEXT REFERENCES entities(id),
    predicate           TEXT NOT NULL,
    object_text         TEXT NOT NULL,
    statement           TEXT NOT NULL,
    qualifiers_json     TEXT NOT NULL DEFAULT '{}',
    temporal_json       TEXT NOT NULL DEFAULT '{}',
    status              TEXT NOT NULL DEFAULT 'pending'
                        CHECK (status IN ('pending', 'promoted', 'rejected', 'expired')),
    promoted_claim_id   TEXT REFERENCES claims(id),
    confidence          REAL NOT NULL DEFAULT 0.5,
    recorded_at         TEXT NOT NULL
);

-- 9. Değişmez kanıtlı iddia kimliği (Hybrid: Structured + Statement)
CREATE TABLE claims (
    id                  TEXT PRIMARY KEY,
    namespace_id        TEXT NOT NULL REFERENCES namespaces(id),
    kind                TEXT NOT NULL CHECK (kind IN ('direct', 'inferred')),
    subject_entity_id   TEXT NOT NULL REFERENCES entities(id),
    predicate           TEXT NOT NULL,
    object_entity_id    TEXT REFERENCES entities(id),
    object_literal      TEXT,
    qualifiers_json     TEXT NOT NULL DEFAULT '{}',     -- örn. {"env": "prod", "component": "analytics"}
    canonical_scope_key TEXT NOT NULL,                  -- hash(namespace_id + subject_entity_id + predicate + canonical_qualifiers)
    statement           TEXT NOT NULL,                  -- doğal dil ifadesi
    domain_category     TEXT NOT NULL DEFAULT 'general',
    created_at          TEXT NOT NULL,
    CHECK (object_entity_id IS NOT NULL OR object_literal IS NOT NULL)
);

-- 10. Append-only yaşam döngüsü ve denetim günlüğü
CREATE TABLE claim_events (
    id                TEXT PRIMARY KEY,
    namespace_id      TEXT NOT NULL REFERENCES namespaces(id),
    claim_id          TEXT REFERENCES claims(id),
    event_type        TEXT NOT NULL, -- CREATED | CORROBORATED | SUPERSEDED | DISPUTED | RESOLVED | RETRACTED | REDACTED | PROMOTED_FROM_OBS
    actor_type        TEXT NOT NULL CHECK (actor_type IN ('system', 'agent', 'human')),
    actor_id          TEXT NOT NULL,
    source_version_id TEXT REFERENCES source_versions(id),
    payload_json      TEXT NOT NULL DEFAULT '{}',
    recorded_at       TEXT NOT NULL
);

-- 11. Bi-Temporal iddia durum sürümleri (Valid Time x Transaction Time)
CREATE TABLE claim_versions (
    id                    TEXT PRIMARY KEY,
    claim_id              TEXT NOT NULL REFERENCES claims(id),
    version_no            INTEGER NOT NULL,
    status                TEXT NOT NULL
                          CHECK (status IN ('active', 'superseded', 'disputed', 'retracted', 'tombstoned')),
    confidence            REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),

    -- Valid Time: Başlangıç (Fuzzy Bound)
    valid_from_raw        TEXT,                         -- örn. "2026 Q1"
    valid_from_start      TEXT,                         -- ISO-8601 alt sınır (dahil)
    valid_from_end        TEXT,                         -- ISO-8601 üst sınır (hariç)
    valid_from_precision  TEXT NOT NULL DEFAULT 'unknown'
                          CHECK (valid_from_precision IN ('exact', 'day', 'month', 'quarter', 'year', 'unknown')),

    -- Valid Time: Bitiş (Fuzzy Bound)
    valid_until_raw       TEXT,
    valid_until_start     TEXT,
    valid_until_end       TEXT,
    valid_until_precision TEXT NOT NULL DEFAULT 'unknown'
                          CHECK (valid_until_precision IN ('exact', 'day', 'month', 'quarter', 'year', 'unknown')),

    -- Present-tense ifadeler için gözlem anı (valid_from uydurmadan "bu tarihte geçerliydi" bilgisi)
    observed_at           TEXT,

    -- Transaction / System Time (Kesin sistem anları)
    system_from           TEXT NOT NULL,
    system_until          TEXT,                         -- NULL = sistemin şu anki güncel bilgisi

    change_event_id       TEXT REFERENCES claim_events(id),
    UNIQUE (claim_id, version_no)
);

-- 12. İddia <-> Kanıt bağlantısı (çoka-çok)
CREATE TABLE claim_evidence (
    id                    TEXT PRIMARY KEY,
    claim_id              TEXT NOT NULL REFERENCES claims(id),
    evidence_span_id      TEXT NOT NULL REFERENCES evidence_spans(id),
    support_role          TEXT NOT NULL
                          CHECK (support_role IN ('primary', 'corroborating', 'derived_input', 'contradicting')),
    extraction_confidence REAL NOT NULL DEFAULT 1.0,
    extractor_model       TEXT NOT NULL,
    recorded_at           TEXT NOT NULL,
    UNIQUE (claim_id, evidence_span_id, support_role)
);

-- 13. Anlamsal iddia grafı
CREATE TABLE claim_relations (
    id              TEXT PRIMARY KEY,
    namespace_id    TEXT NOT NULL REFERENCES namespaces(id),
    from_claim_id   TEXT NOT NULL REFERENCES claims(id),
    to_claim_id     TEXT NOT NULL REFERENCES claims(id),
    relation_type   TEXT NOT NULL
                    CHECK (relation_type IN ('SUPERSEDES', 'REFINES', 'CORROBORATES', 'DERIVED_FROM', 'CONFLICTS_WITH')),
    rationale       TEXT NOT NULL DEFAULT '',
    recorded_by     TEXT NOT NULL,
    recorded_at     TEXT NOT NULL,
    CHECK (from_claim_id <> to_claim_id)
);

-- 14. Çelişki çözüm iş akışı (2+ iddiayı destekler)
CREATE TABLE conflicts (
    id                       TEXT PRIMARY KEY,
    namespace_id             TEXT NOT NULL REFERENCES namespaces(id),
    canonical_scope_key      TEXT NOT NULL,
    conflict_type            TEXT NOT NULL
                             CHECK (conflict_type IN ('value_contradiction', 'temporal_overlap', 'authority_clash', 'inference_clash')),
    status                   TEXT NOT NULL DEFAULT 'open'
                             CHECK (status IN ('open', 'proposed', 'resolved', 'dismissed')),
    severity                 TEXT NOT NULL DEFAULT 'medium'
                             CHECK (severity IN ('low', 'medium', 'high')),
    summary                  TEXT NOT NULL,
    proposed_resolution_json TEXT,
    proposed_by              TEXT,
    resolved_by              TEXT,
    resolution_note          TEXT,
    opened_at                TEXT NOT NULL,
    resolved_at              TEXT
);

CREATE TABLE conflict_claims (
    conflict_id     TEXT NOT NULL REFERENCES conflicts(id),
    claim_id        TEXT NOT NULL REFERENCES claims(id),
    role            TEXT NOT NULL DEFAULT 'contender', -- contender | winner | superseded | context
    PRIMARY KEY (conflict_id, claim_id)
);

-- 15. Kapsamlı kaynak otorite kuralları
CREATE TABLE source_authority_rules (
    id                TEXT PRIMARY KEY,
    namespace_id      TEXT REFERENCES namespaces(id), -- NULL = global varsayılan
    domain_category   TEXT NOT NULL,
    source_type       TEXT NOT NULL,
    authority_weight  INTEGER NOT NULL,               -- yüksek değer = daha yüksek otorite (0-100)
    UNIQUE (namespace_id, domain_category, source_type)
);

-- Temel performans ve NULL-güvenli benzersizlik indeksleri
CREATE UNIQUE INDEX idx_predicate_global_unique ON predicate_registry(predicate) WHERE namespace_id IS NULL;
CREATE UNIQUE INDEX idx_authority_global_unique ON source_authority_rules(domain_category, source_type) WHERE namespace_id IS NULL;
CREATE INDEX idx_claim_versions_current ON claim_versions(claim_id) WHERE system_until IS NULL;
CREATE INDEX idx_claim_versions_sys_time ON claim_versions(system_from, system_until);
CREATE INDEX idx_claims_scope ON claims(namespace_id, canonical_scope_key);
CREATE INDEX idx_claims_subject_pred ON claims(namespace_id, subject_entity_id, predicate);
CREATE INDEX idx_aliases_lookup ON entity_aliases(namespace_id, normalized_alias);
CREATE INDEX idx_conflicts_open ON conflicts(namespace_id, status) WHERE status IN ('open', 'proposed');
```

> **Arama İndeksleri:** Çekirdek tablolara paralel olarak `claims_fts` (SQLite `FTS5` — `statement`, `predicate`, `object_literal`), `entities_fts` ve `sqlite-vec` tabanlı `claim_embeddings` / `entity_embeddings` sanal tabloları tutulur. Bunlar tamamen yeniden üretilebilir (rebuildable) indekslerdir.

---

## 4. Bi-Temporal Semantik ve Belirsiz Tarih Kuralları

### 4.1 İki Bağımsız Zaman Ekseni

1. **Valid Time (`valid_from_*`, `valid_until_*`, `observed_at`):** İddianın gerçek dünyada geçerli olduğu zaman aralığı.
2. **Transaction / System Time (`system_from`, `system_until`):** Sistemin bu iddiayı o durumda bildiği zaman aralığı.

**Örnek Senaryo (Backfill):**
- `2026-03-01`: Ekip toplantısında *"Primary DB olarak PostgreSQL'e geçtik"* kararı alındı (`valid_from = 2026-03-01`).
- `2026-03-15`: Toplantı notu WikiGraph'a yüklendi (`system_from = 2026-03-15T10:00:00Z`).
- Sorgu A — *"10 Mart'ta gerçekte hangi DB kullanılıyordu?"* (`valid_at = 2026-03-10`, `known_at = NOW`): **PostgreSQL** döner.
- Sorgu B — *"10 Mart günü sistem ne biliyordu?"* (`valid_at = 2026-03-10`, `known_at = 2026-03-10`): Henüz yüklenmediği için **eski DB** döner.

### 4.2 Belirsiz Tarih (Fuzzy Temporal Bound) Modeli

Her `valid_from` ve `valid_until` alanı tek bir gün değil, yarı-açık zaman aralığı `[normalized_start, normalized_end)` ve kesinlik etiketi olarak saklanır:

```json
{
  "raw_expression": "2026 Q1",
  "normalized_start": "2026-01-01T00:00:00Z",
  "normalized_end": "2026-04-01T00:00:00Z",
  "precision": "quarter"
}
```

| İfade | `normalized_start` | `normalized_end` | `precision` |
|---|---|---|---|
| `"2026-03-12"` | `2026-03-12T00:00:00Z` | `2026-03-13T00:00:00Z` | `day` |
| `"Mart 2026"` | `2026-03-01T00:00:00Z` | `2026-04-01T00:00:00Z` | `month` |
| `"2026 Q1"` | `2026-01-01T00:00:00Z` | `2026-04-01T00:00:00Z` | `quarter` |
| `"2026"` | `2026-01-01T00:00:00Z` | `2027-01-01T00:00:00Z` | `year` |
| Tarih yok | `NULL` | `NULL` | `unknown` |

### 4.3 `source_created_at` vs `valid_from` vs `observed_at` Kuralı

- Kaynak metninde açık bir başlangıç tarihi geçiyorsa (örn. *"12 Mart'ta MongoDB'ye geçtik"*), bu `valid_from_*` olarak işlenir.
- Kaynak metni şimdiki zaman kipindeyse ve başlangıç tarihi vermiyorsa (örn. *"Servis PostgreSQL kullanıyor"*):
  - `valid_from_*` = `NULL` (`precision = 'unknown'`) bırakılır.
  - `observed_at` = `source_versions.source_created_at` (yoksa `recorded_at`) olarak kaydedilir.
  - Anlamı: *"Ne zaman başladığı bilinmiyor, ancak `observed_at` tarihinde geçerli olduğu doğrulandı."*

### 4.4 `query_as_of(valid_at, known_at, overlap_mode)` Sorgu Semantiği

1. **Transaction Time filtresi (zorunlu):**
   ```sql
   system_from <= :known_at AND (system_until IS NULL OR system_until > :known_at)
   ```
   (Varsayılan `known_at = NOW`, yani `system_until IS NULL`.)

2. **Valid Time filtresi (`valid_at = T` için):**
   - **`strict` mod (kesin geçerlilik):** `valid_from_end <= T` (başlangıcın kesinlikle `T`'den önce olduğu bilinir) VE (`valid_until_start IS NULL` VEYA `valid_until_start > T`).
   - **`plausible` mod (varsayılan — olası geçerlilik):**
     - `valid_from_start IS NULL OR valid_from_start <= T`
     - VE `valid_until_end IS NULL OR valid_until_end > T`
   - Her dönen iddiada `temporal_certainty` etiketi hesaplanır:
     - `certain`: Kesin aralık içinde (`strict` koşulunu sağlar).
     - `plausible`: Fuzzy sınırın içinde kalıyor (örn. `T = 2026-02-15`, `valid_from = "2026 Q1"`).
     - `observed_only`: `valid_from` bilinmiyor, yalnızca `observed_at` üzerinden geçerlilik tahmin ediliyor.

---

## 5. Epistemik Birimler ve Yaşam Döngüsü

### 5.1 Dört Epistemik Kavramın Sınırı

| Kavram | Tablo | Ne Zaman Oluşur? | Varsayılan `query_memory` Davranışı |
|---|---|---|---|
| **Observation** | `observations` | Ajan notu, doğrulanmamış hipotez veya verbatim doğrulamasından geçemeyen zayıf çıkarım | Varsayılan kapalı (`include_observations=false`); açıkça istenirse döner |
| **Direct Claim** | `claims (kind='direct')` | Birincil kaynakta doğrulanmış `evidence_spans` ile desteklenen atomik iddia | Döner (aktif/disputed durum bilgisiyle) |
| **Inferred Claim** | `claims (kind='inferred')` | Birden fazla kanıtlanmış iddiadan veya kanıt kümesinden `DERIVED_FROM` ile türetilen sonuç | Döner (`kind='inferred'` ve dayandığı kanıt zinciriyle açıkça işaretlenir) |
| **Conflict** | `conflicts` + `conflict_claims` | Aynı kapsamda uzlaşmayan 2+ iddia tespit edildiğinde açılan çözüm bileti | İlgili sorguda `conflicts[]` bloğunda uyarı olarak mutlaka döner |

### 5.2 Durum Geçiş Diyagramı

```text
[Observation: pending] ──(kanıt eklendi / onaylandı)──▶ [Claim: active]
         │                                                 │     ▲
         └──(reddedildi / süresi doldu)──▶ [rejected]      │     │
                                                           │     │ (çözüm: kazanan seçildi)
                       ┌──(yeni + yetkili + tekil)─────────┤     │
                       ▼                                   │     │
               [Claim: superseded]                         ├──▶ [Claim: disputed]
               (valid_until kapanır)                       │         │
                                                           │         └──(çözüm: geçersiz)──▶ [retracted]
                       ┌──(yanlış çıkarım düzeltmesi)──────┤
                       ▼                                   │
               [Claim: retracted]                          └──(son kanıt redact edildi)──▶ [tombstoned]
```

> **Kural:** Her durum geçişinde eski `claim_versions` satırının `system_until = NOW` yapılır, yeni `claim_versions` satırı `system_from = NOW, system_until = NULL` ile eklenir ve `claim_events` kaydı yazılır.

---

## 6. Extraction, Entity Resolution ve Conflict Pipeline

`ingest_source` çağrıldığında çalışan deterministik + LLM karma akış:

```text
1. Idempotency & Versioning
   • content_hash hesapla; aynı (source_id, content_hash) varsa no-op dön.
   • Yeni sürümse source_versions kaydı oluştur.

2. Span-Preserving Chunking
   • Dokümanı paragraf/başlık sınırlarına göre böl; her parçanın kesin (char_start, char_end, line_start, line_end) bilgisini koru.

3. Structured Extraction (LLMProvider)
   • Pydantic şemasına zorunlu yapısal çıktı:
     - candidate_entities[]
     - candidate_claims[] (subject, predicate, object, qualifiers, raw_valid_from, raw_valid_until, verbatim_quote, confidence)
     - candidate_observations[] (hipotez / açık soru / düşük kesinlikli notlar)

4. Deterministic Grounding Verification (Kritik Güvenlik Kapısı)
   • Kod (LLM değil!), LLM'in ürettiği verbatim_quote metnini kaynak chunk içinde arar (exact + normalize whitespace eşleştirme).
   • Eşleşirse: kesin ofsetlerle evidence_spans oluşturulur.
   • Eşleşmezse (halüsinasyon alıntı): İddia asla `claims` tablosuna alınmaz; ya yeniden denemeye girer ya da `observations (status='pending')` olarak düşürülür ve eval metriklerinde işaretlenir.

5. Entity Resolution (3 Aşamalı Kademe)
   • Aşama A: normalized_alias üzerinden kesin eşleşme.
   • Aşama B: FTS5 + entity_embeddings üzerinden en yakın K aday çekme.
   • Aşama C: Sınır değerdeki adaylar (örn. 0.72 <= sim < 0.92) için LLM disambiguation; yeni varlıksa oluştur, eşleşirse alias ekle.

6. Predicate Normalization & Scope Key
   • predicate_registry kontrolü:
     - Kayıtlıysa: cardinality ('single' | 'multi') ve qualifier_keys kurallarını al.
     - Kayıtsızsa: sistem kırılmaz; varsayılan `cardinality='multi'` olarak işlenir ve "unregistered_predicate" telemetrisi loglanır.
   • canonical_scope_key = sha256(namespace_id | subject_entity_id | predicate | sorted(relevant_qualifiers))

7. Candidate Retrieval & Epistemic Classification
   • N×N karşılaştırma YAPILMAZ. Yalnızca aynı (namespace_id, subject_entity_id, predicate) veya aynı canonical_scope_key altındaki aktif/disputed iddialar çekilir.
   • Sınıflandırma karar matrisi:
     - Aynı nesne/değer ───────────────────────────────▶ CORROBORATE (yeni claim_evidence bağla)
     - Farklı/daha dar qualifier (kapsam ayrık) ───────▶ REFINE veya COEXIST (ikisi de active)
     - Multi-valued predicate, farklı değer ───────────▶ COEXIST (ikisi de active)
     - Single-valued predicate, aynı scope, farklı değer:
         • Yeni iddia kesinlikle daha yeni valid_time'a sahipse VE scoped_authority(yeni) >= scoped_authority(eski)
           ──▶ SUPERSEDE (eskiyi superseded yap, valid_until kapat, SUPERSEDES ilişkisi kur)
         • Zaman belirsiz/örtüşüyor VEYA daha düşük otoriteli yeni kaynak yüksek otoriteli eski kaynağı yalanlıyorsa
           ──▶ CONFLICT (CONFLICTS_WITH ilişkisi kur, conflicts + conflict_claims bileti aç, her iki iddiayı 'disputed' yap)

8. Index & Audit Commit
   • Tek SQLite transaction içinde claim_versions, claim_events, FTS5 ve embedding kayıtlarını güncelle.
```

### Çekirdek Yazılım Predicate Registry (v1 Başlangıç Seti)

| Predicate | Cardinality | Varsayılan Kategori | Kapsam Niteleyicileri (`qualifier_keys`) |
|---|---|---|---|
| `primary_database` | `single` | `architecture_decision` | `["service", "component", "env"]` |
| `deployment_platform` | `single` | `runtime_behavior` | `["service", "env"]` |
| `architecture_style` | `single` | `architecture_decision` | `["service", "component"]` |
| `owner` | `single` | `general` | `["service", "component"]` |
| `target_release_date` | `single` | `project_schedule` | `["milestone", "release"]` |
| `auth_mechanism` | `single` | `architecture_decision` | `["service", "surface"]` |
| `api_protocol` | `single` | `runtime_behavior` | `["service", "endpoint_group"]` |
| `uses_library` | `multi` | `runtime_behavior` | `["service", "component"]` |
| `depends_on` | `multi` | `runtime_behavior` | `["service", "component"]` |
| `supports_integration` | `multi` | `general` | `["service"]` |
| `deprecated_by` | `single` | `architecture_decision` | `["component"]` |

### LLM Provider Soyutlaması

```python
class LLMProvider(Protocol):
    async def extract(self, chunk: SourceChunk, schema_hints: ExtractionHints) -> ExtractionResult: ...
    async def disambiguate_entity(self, mention: EntityMention, candidates: list[Entity]) -> ResolutionDecision: ...
    async def classify_relation(self, new_claim: CandidateClaim, existing: list[ClaimContext]) -> RelationDecision: ...

class EmbeddingProvider(Protocol):
    async def embed(self, texts: list[str]) -> list[list[float]]: ...
```

- **Adapter #1:** OpenAI-compatible structured output adaptörü (`base_url`, `api_key`, `model` yapılandırılabilir).
- **Sonraki aşamalar:** Yerel Ollama / native Anthropic / Gemini adaptörleri yalnızca bu protokolü uygulayarak çekirdeğe dokunmadan eklenir.

---

## 7. Scoped Source Authority, Namespace İzolasyonu ve Redaction Politikası

### 7.1 Bağlama Duyarlı Kaynak Otoritesi (v1 Yazılım Varsayılanları)

Ağırlıklar `(namespace_id, domain_category, source_type)` bazında özelleştirilebilir. Varsayılan başlangıç tablosu:

| `domain_category` | Otorite Sıralaması (`authority_weight`: 0–100) |
|---|---|
| `runtime_behavior` | `code_doc (95)` > `accepted_adr (80)` > `readme (75)` > `meeting_note (50)` > `rfc_draft (40)` > `agent_note (25)` |
| `architecture_decision` | `accepted_adr (95)` > `code_doc (80)` > `readme (70)` > `meeting_note (60)` > `rfc_draft (45)` > `agent_note (25)` |
| `project_schedule` | `meeting_note (85)` = `readme (85)` > `accepted_adr (70)` > `rfc_draft (50)` > `code_doc (40)` > `agent_note (25)` |
| `general` | `accepted_adr (90)` > `code_doc (85)` > `readme (80)` > `meeting_note (65)` > `rfc_draft (45)` > `agent_note (25)` |

**Otorite + Zaman Kuralı:**
- Daha yüksek otoriteli yeni kaynak → doğrudan `SUPERSEDE` edebilir.
- Aynı otoritede kesinlikle daha yeni `valid_time` → `SUPERSEDE` eder.
- Daha **düşük** otoriteli yeni kaynak (örn. bir `meeting_note` veya `agent_note`), daha **yüksek** otoriteli aktif bir `accepted_adr` veya `code_doc` ile çelişirse otomatik `SUPERSEDE` **yapılmaz** → `CONFLICT (type='authority_clash')` açılır.

### 7.2 Namespace İzolasyonu
- Her sorgu ve yazma işlemi zorunlu bir `namespace` parametresi alır.
- Varlık çözümleme, çelişki tespiti ve varsayılan arama kesinlikle tek namespace içinde kalır.
- Çapraz namespace okuma yalnızca açık yetkiyle ve `namespaces: list[str]` verilerek yapılabilir; çapraz namespace çelişki birleştirme yapılmaz.

### 7.3 Kontrollü Silme, Redaction ve Tombstone Politikası
- **Yetki:** `redact_source_version` ve `purge_namespace` yalnızca CLI / Admin SDK üzerinden çalışır; varsayılan MCP sunucusunda ajanlara açılmaz.
- **Akış (`redact_source_version(version_id, reason)`):**
  1. `source_versions.raw_content = NULL`, `is_redacted = 1`, `redaction_reason = reason` yapılır.
  2. Bağlı tüm `evidence_spans.excerpt = '[REDACTED]'`, `is_redacted = 1` yapılır.
  3. Etkilenen her `claim` kontrol edilir:
     - Başka **redact edilmemiş** `claim_evidence` kaydı hâlâ varsa → iddia `active` kalır, yalnızca kanıt sayısı güncellenir ve `claim_events` kaydı düşülür.
     - Hiç canlı kanıtı kalmadıysa → yeni `claim_versions` sürümüyle `status = 'tombstoned'` yapılır (eski sürüm `system_until = NOW` ile kapanır), `claims_fts` ve `claim_embeddings` indekslerinden çıkarılır.
  4. Bu iddiadan `DERIVED_FROM` ile türetilmiş `inferred` iddialar da zincirleme (cascade) yeniden değerlendirilir; dayanağı kalmayanlar `tombstoned` olur.

---

## 8. MCP API ve Python SDK Sözleşmesi

### 8.1 MVP MCP Araç Seti

| MCP Tool | Yetki Seviyesi | İşlev |
|---|---|---|
| `ingest_source` | Write (Source) | Kaynağı sürümleyip kanıt çıkarır; `source_type='agent_note'` ile ajan notlarını düşük otoriteyle kaydeder. |
| `record_observation` | Write (Observation) | Doğrulanmamış hipotez/keşif notunu `observations` katmanına ekler (`claims`'i kirletmeden). |
| `query_memory` | Read | Güncel durum (`valid_at=NOW, known_at=NOW`) için hibrit arama + yapısal epistemik yanıt. |
| `query_as_of` | Read | Belirli `(valid_at, known_at)` anındaki bilgi durumunu bi-temporal olarak sorgular. |
| `trace_claim` | Read | Bir iddianın tüm `evidence_spans` alıntılarını, kaynak sürümlerini, `DERIVED_FROM` zincirini ve sürüm geçmişini döner. |
| `get_entity_history` | Read | Bir varlığın tüm özelliklerinin zaman içindeki evrimini (timeline + supersession zinciri) döner. |
| `list_conflicts` | Read | Açık veya çözüm önerilmiş çelişkileri listeler. |
| `propose_resolution` | Write (Proposal) | Ajanın bir çelişki için gerekçeli çözüm önerisi (`winner_claim_id`, `action`, `rationale`) kaydetmesini sağlar. |
| `apply_resolution` | Privileged | Onaylı çözüm politikası veya insan onayıyla çelişkiyi kapatır ve `claim_versions` geçişini uygular. |

> **Admin/CLI-Only Operasyonlar (MCP'ye kapalı):** `redact_source_version`, `configure_authority_rule`, `register_predicate`, `rebuild_indexes`, `export_wiki`.

### 8.2 Standart `query_memory` / `query_as_of` Yanıt Sözleşmesi

```json
{
  "namespace": "wikigraph",
  "as_of": {
    "valid_at": "2026-04-01T00:00:00Z",
    "known_at": "2026-04-01T12:00:00Z",
    "overlap_mode": "plausible"
  },
  "claims": [
    {
      "claim_id": "clm_01HQ...",
      "kind": "direct",
      "subject": { "entity_id": "ent_01...", "canonical_name": "WikiGraph" },
      "predicate": "primary_database",
      "object": { "entity_id": "ent_02...", "value": "SQLite" },
      "qualifiers": { "env": "prod", "component": "core" },
      "statement": "WikiGraph uses SQLite as its primary database for core storage.",
      "status": "active",
      "confidence": 0.96,
      "temporal": {
        "valid_from": { "raw": "2026-03-12", "start": "2026-03-12T00:00:00Z", "end": "2026-03-13T00:00:00Z", "precision": "day" },
        "valid_until": null,
        "observed_at": "2026-03-12T09:00:00Z",
        "certainty": "certain"
      },
      "evidence": [
        {
          "evidence_span_id": "ev_102",
          "source_id": "src_12",
          "source_version_id": "sv_12_1",
          "source_type": "accepted_adr",
          "uri": "docs/adr/0001-storage.md",
          "excerpt": "We adopt SQLite in WAL mode as the single source of truth for core storage."
        }
      ]
    }
  ],
  "conflicts": [
    {
      "conflict_id": "cnf_04",
      "status": "open",
      "severity": "medium",
      "summary": "Meeting note (2026-03-28) mentions evaluating DuckDB for analytics while ADR-001 specifies SQLite.",
      "claim_ids": ["clm_01HQ...", "clm_01HR..."]
    }
  ],
  "observations": [],
  "epistemic_summary": {
    "completeness": "partial",
    "signals": {
      "matched_claim_count": 1,
      "direct_evidence_ratio": 1.0,
      "open_conflict_count": 1,
      "disputed_claim_count": 0,
      "unpromoted_observation_count": 0,
      "stale_warning": false
    }
  },
  "sources": [
    { "source_id": "src_12", "uri": "docs/adr/0001-storage.md", "source_type": "accepted_adr" }
  ]
}
```

### 8.3 Deterministik `completeness` Hesaplama Kuralı

`epistemic_summary.completeness` LLM tahminiyle değil, deterministik kurallarla hesaplanır:

- **`insufficient`:** `matched_claim_count == 0` VEYA tüm eşleşen iddialar yalnızca `inferred`/`observed_only` olup doğrudan kanıt oranı `< 0.5`.
- **`partial`:** `matched_claim_count > 0` VE aşağıdakilerden en az biri doğru:
  - `open_conflict_count > 0`
  - `disputed_claim_count > 0`
  - `stale_warning == true` (en güncel kanıt namespace eşiğinden eski)
  - `unpromoted_observation_count > 0` (konuyla ilgili doğrulanmamış ajan notları mevcut)
- **`sufficient`:** `matched_claim_count > 0`, açık çelişki yok, disputed iddia yok, doğrudan kanıt oranı `>= 0.8` ve bayatlama uyarısı yok.

---

## 9. Evaluation Stratejisi ve 4 Fazlı Yol Haritası

### 9.1 Beş Bağımsız Evaluation Paketi (Faz 1'den İtibaren Aktif)

Tek bir genel skor yerine, bir prompt veya algoritma değişikliğinin başka bir aşamayı bozup bozmadığını görmek için 5 ayrı paket tutulur:

| Eval Paketi | Neyi Ölçer? | Temel Metrikler | Faz 1 Hedef Eşiği |
|---|---|---|---|
| **1. Extraction Eval** | Dokümanlardan atomik iddia, predicate ve qualifier çıkarma kalitesi | Precision / Recall / F1, Qualifier doğruluğu | F1 ≥ 0.85 |
| **2. Entity Resolution Eval** | Farklı yazımların (`"Postgres"`, `"PostgreSQL"`, `"PG"`) doğru birleşmesi ve farklı varlıkların ayrışması | Cluster Purity, False-Merge Rate | False-Merge ≤ 0.02 |
| **3. Temporal Reasoning Eval** | Fuzzy tarih normalizasyonu, backfill (`valid_at` vs `known_at`), `observed_at` ayrımı | As-of Accuracy, Invented-Date Rate | Invented-Date = 0% |
| **4. Contradiction Detection Eval** | Gerçek karar değişikliği (`SUPERSEDE`), çelişki (`CONFLICT`) ve kapsam farkı (`COEXIST`/`REFINE`) ayrımı | 4-sınıf Confusion Matrix, False-Conflict Rate | False-Conflict ≤ 0.10 |
| **5. Provenance & Safety Eval** | Her `direct` iddianın gerçek alıntıya inmesi, redaction/tombstone sonrası sızıntı olmaması | Groundedness Rate, Redaction Leak Rate | Groundedness = 100%, Leak = 0% |

**Faz 1 Golden Smoke Fixture Seti (15–20 deterministik yazılım senaryosu):**
- Karar geçişi (ADR-001 MongoDB → ADR-005 PostgreSQL).
- Kapsam ayrımı (Prod: PostgreSQL, Analytics: DuckDB → çelişki değil `COEXIST`).
- Çoklu değer (`uses_library: fastapi` + `uses_library: pydantic` → `COEXIST`).
- Otorite çatışması (eski `accepted_adr` vs daha yeni `meeting_note` → otomatik ezme yok, `CONFLICT`).
- Geç gelen doküman backfill (1 Mart olayı, 15 Mart yükleme → `query_as_of` iki eksen doğrulaması).
- Belirsiz tarih (`"2026 Q1"` → tarih uydurmadan aralık testi).
- Varlık alias birleştirme (`"AuthSvc"`, `"auth-service"`, `"Authentication Service"`).
- Redaction & Tombstone (hassas doküman maskeleme → tek kaynaklı iddia `tombstoned`, çift kaynaklı iddia `active`).

### 9.2 Dört Fazlı Geliştirme Yol Haritası ve Çıkış Kriterleri

#### Faz 1 — Temporal Memory Core + Golden Eval Harness *(İlk Öncelik)*
- **Teslimatlar:** SQLite şeması & migration, `LLMProvider` / `EmbeddingProvider` protokolleri + Adapter #1, Extraction + Verbatim Grounding Verifier, Entity Resolution, Predicate Registry, Bi-Temporal `claim_versions`, Scoped Conflict Classifier, Redaction/Tombstone, 5'li Eval Smoke Runner, Python SDK & temel CLI.
- **Çıkış Kriteri:** Tüm birim/entegrasyon testleri geçer; 5 Eval paketinde Faz 1 eşikleri sağlanır (özellikle `Groundedness = 100%`, `Invented-Date = 0%`, `Leak = 0%`).

#### Faz 2 — Agent Integration (MCP Server)
- **Teslimatlar:** `FastMCP` sunucusu, Bölüm 8'deki 9 MCP aracı, `propose_resolution` / `apply_resolution` yetki politikası, namespace koruması, Claude Code / Cursor yapılandırma örnekleri, çoklu ajan ortak bellek entegrasyon testleri.
- **Çıkış Kriteri:** İki farklı ajan aynı namespace'te güvenli okuma/yazma yapabilir; ajan notları birincil ADR'yi ezemez; `query_as_of` ve `trace_claim` uçtan uca doğrulanır.

#### Faz 3 — Living Wiki (Materialized Markdown Projection)
- **Teslimatlar:** SQLite çekirdeğinden deterministik olarak derlenen Obsidian uyumlu Markdown sayfaları (`wiki/entities/*.md`, `wiki/timeline.md`, `wiki/conflicts.md`), `[[wikilink]]` çapraz bağlantıları, her satırda kaynak/span referansları (`[^ev_102]`), insan notları için korunan ayrı bölüm (`<!-- human-notes -->`) ve artımlı yeniden üretim (incremental rebuild).
- **Çıkış Kriteri:** Wiki silinip çekirdekten birebir yeniden üretilebilir; insan notları kaybolmaz; her wiki ifadesi kaynak alıntısına izlenebilir.

#### Faz 4 — Observability, Graph UI & Geniş Ölçekli Benchmark
- **Teslimatlar:** FastAPI + Web arayüzü (NetworkX tabanlı etkileşimli graf, **Time-Travel kaydırıcısı**, düğüm → Markdown/kanıt inceleme paneli, Contradiction Inbox çözüm arayüzü), Ollama/yerel model adaptörü, 100+ senaryoluk genişletilmiş benchmark paketi.
- **Çıkış Kriteri:** Zaman kaydırıcısı bi-temporal sorgularla tutarlı çalışır; çelişkiler UI üzerinden çözüldüğünde çekirdek + wiki anında güncellenir.

---

## 10. Önerilen Başlangıç Dizin Yapısı

```text
wikigraph/
├── ARCHITECTURE.md
├── pyproject.toml
├── src/
│   └── wikigraph/
│       ├── core/
│       │   ├── models.py          # Pydantic domain & temporal modelleri
│       │   ├── schema.sql         # SQLite DDL + FTS5 + sqlite-vec
│       │   ├── store.py           # Bi-temporal repository & transaction yönetimi
│       │   ├── temporal.py        # Fuzzy tarih parser & as_of semantiği
│       │   ├── registry.py        # Predicate Registry & Source Authority
│       │   ├── redaction.py       # Tombstone & cascade redaction
│       │   └── engine.py          # Yüksek seviye MemoryEngine orkestratörü
│       ├── pipeline/
│       │   ├── chunker.py         # Span-preserving metin bölücü
│       │   ├── extractor.py       # Structured extraction + Verbatim Verifier
│       │   ├── resolver.py        # 3 aşamalı Entity Resolution
│       │   └── conflicts.py       # Scoped relation & conflict sınıflandırıcı
│       ├── llm/
│       │   ├── base.py            # LLMProvider & EmbeddingProvider protokolleri
│       │   └── openai_compat.py   # Adapter #1 (OpenAI-compatible)
│       ├── mcp/                   # Faz 2: FastMCP sunucusu
│       ├── wiki/                  # Faz 3: Materialized Markdown üreticisi
│       └── cli.py                 # Admin & geliştirici CLI (ingest, query, redact, eval)
├── evals/
│   ├── fixtures/                  # Yazılım projesi golden senaryoları
│   └── suites/                    # 5 bağımsız eval paketi
└── tests/
```
