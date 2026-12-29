"""Small synthetic corpus used by the `demo` command and mirrored in examples/."""
from __future__ import annotations

from .models import Document, Qrels, Query

DOCUMENTS = [
    Document("photosynthesis", "Photosynthesis converts sunlight, water and carbon dioxide "
             "into glucose and oxygen inside chloroplasts. Light reactions split water "
             "and produce ATP and NADPH for the Calvin cycle.", "Photosynthesis"),
    Document("mitochondria", "Mitochondria generate most cellular ATP through oxidative "
             "phosphorylation. The electron transport chain pumps protons across the "
             "inner membrane and ATP synthase uses the gradient.", "Mitochondria"),
    Document("tcp", "TCP provides reliable ordered byte streams over IP. It uses sequence "
             "numbers, acknowledgements, retransmission and congestion control with a "
             "sliding window to handle packet loss.", "TCP"),
    Document("dns", "DNS translates domain names into IP addresses through recursive "
             "resolvers, root servers and authoritative name servers. Records such as A, "
             "AAAA and CNAME are cached with a time to live.", "DNS"),
    Document("bm25", "BM25 is a ranking function that scores documents by term frequency "
             "saturation and document length normalization. It remains a strong baseline "
             "for lexical search and hybrid retrieval.", "BM25 ranking"),
    Document("embeddings", "Dense embeddings map text into vectors so semantic similarity "
             "becomes cosine distance. Vector indexes such as HNSW make nearest neighbour "
             "search fast for retrieval augmented generation.", "Dense embeddings"),
    Document("chunking", "Chunking splits documents into passages for indexing. Fixed "
             "windows with overlap are simple, while sentence aware chunking preserves "
             "meaning and improves retrieval recall.", "Chunking strategies"),
    Document("transformers", "Transformers use self attention to model relationships "
             "between tokens in parallel. Multi head attention, positional encoding and "
             "feed forward layers form the encoder and decoder blocks.", "Transformers"),
    Document("git", "Git is a distributed version control system. Commits form a directed "
             "acyclic graph, branches are movable pointers, and merges combine histories "
             "from different lines of development.", "Git"),
    Document("sql-index", "A B-tree index speeds SQL queries by keeping keys sorted so "
             "lookups, range scans and ordering avoid full table scans. Indexes cost "
             "storage and slow down writes.", "SQL indexes"),
    Document("sourdough", "Sourdough bread relies on a starter of wild yeast and lactic "
             "acid bacteria. Long fermentation develops flavour, and a hot Dutch oven "
             "gives a crisp crust.", "Sourdough"),
    Document("espresso", "Espresso extraction forces hot water through finely ground coffee "
             "at nine bars of pressure. Grind size, dose and yield control bitterness "
             "and sweetness in the cup.", "Espresso"),
]

QUERIES = [
    Query("q1", "how do plants convert sunlight into glucose and oxygen"),
    Query("q2", "which organelle produces ATP by oxidative phosphorylation"),
    Query("q3", "reliable ordered delivery retransmission congestion control"),
    Query("q4", "translate domain names to IP addresses resolver cache"),
    Query("q5", "lexical ranking term frequency document length normalization"),
    Query("q6", "semantic vector search cosine similarity nearest neighbour"),
    Query("q7", "split documents into passages overlap sentence aware"),
    Query("q8", "self attention multi head positional encoding tokens"),
    Query("q9", "fermentation starter wild yeast bread crust"),
    Query("q10", "quantum error correction surface codes"),  # deliberately unanswerable
]

QRELS: Qrels = {
    "q1": {"photosynthesis": 2, "mitochondria": 1},
    "q2": {"mitochondria": 2, "photosynthesis": 1},
    "q3": {"tcp": 2, "dns": 1},
    "q4": {"dns": 2, "tcp": 1},
    "q5": {"bm25": 2, "embeddings": 1, "chunking": 1},
    "q6": {"embeddings": 2, "bm25": 1},
    "q7": {"chunking": 2, "embeddings": 1},
    "q8": {"transformers": 2, "embeddings": 1},
    "q9": {"sourdough": 2, "espresso": 1},
    "q10": {"transformers": 1},  # judged relevant but lexically unreachable
}
