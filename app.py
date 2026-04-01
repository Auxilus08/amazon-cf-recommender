"""
app.py — Streamlit Frontend
Amazon CF Recommender — Big Data Edition

A lightweight, Amazon-inspired product recommendation interface.
Loads the pre-computed PySpark similarity model and serves fast recommendations.

Tabs:
    1. Recommendations — Search products and get "Customers also bought" suggestions
    2. How It Works — Step-by-step algorithm explanation with visuals
    3. Big Data Pipeline — PySpark architecture and performance metrics
    4. Evaluation — Precision@K, Recall@K, coverage metrics

Run: streamlit run app.py
"""

import os
import io

import streamlit as st
import pandas as pd

from utils.recommender import ItemBasedCF

# ── Page Configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="ShopSmart AI — Product Recommendations",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS — Amazon-Inspired Design ─────────────────────────────────────
st.markdown("""
<style>
    /* Import Google Font */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* Root Variables */
    :root {
        --amazon-orange: #FF9900;
        --amazon-dark: #131921;
        --amazon-light: #232F3E;
        --card-bg: #1A1F2E;
        --success: #00D26A;
        --glow: rgba(255, 153, 0, 0.3);
    }

    /* Global Styles */
    .stApp {
        font-family: 'Inter', sans-serif;
    }

    /* Header Banner */
    .hero-banner {
        background: linear-gradient(135deg, #131921 0%, #232F3E 50%, #37475A 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        border: 1px solid rgba(255, 153, 0, 0.2);
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
        position: relative;
        overflow: hidden;
    }
    .hero-banner::before {
        content: '';
        position: absolute;
        top: -50%;
        right: -20%;
        width: 400px;
        height: 400px;
        background: radial-gradient(circle, rgba(255,153,0,0.08) 0%, transparent 70%);
        border-radius: 50%;
    }
    .hero-banner h1 {
        color: #FFFFFF;
        font-size: 2.2rem;
        font-weight: 800;
        margin: 0 0 0.5rem;
        letter-spacing: -0.5px;
    }
    .hero-banner .subtitle {
        color: #A0AEC0;
        font-size: 1rem;
        font-weight: 400;
    }
    .hero-banner .badge {
        display: inline-block;
        background: linear-gradient(135deg, #FF9900, #FF6600);
        color: #000;
        padding: 4px 14px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 700;
        margin-top: 0.75rem;
        letter-spacing: 0.5px;
        text-transform: uppercase;
    }

    /* Product Cards */
    .product-card {
        background: linear-gradient(145deg, #1A1F2E, #151A26);
        border-radius: 14px;
        padding: 1.4rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(255, 153, 0, 0.12);
        transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
        position: relative;
        overflow: hidden;
    }
    .product-card:hover {
        border-color: rgba(255, 153, 0, 0.5);
        box-shadow: 0 8px 30px rgba(255, 153, 0, 0.12);
        transform: translateY(-2px);
    }
    .product-card::after {
        content: '';
        position: absolute;
        top: 0; left: 0;
        width: 3px;
        height: 100%;
        background: linear-gradient(180deg, #FF9900, #FF6600);
        border-radius: 3px 0 0 3px;
    }
    .product-title {
        color: #FFFFFF;
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 0.4rem;
    }
    .product-category {
        color: #A0AEC0;
        font-size: 0.82rem;
        margin-bottom: 0.5rem;
    }
    .similarity-score {
        display: inline-block;
        background: rgba(255, 153, 0, 0.12);
        color: #FF9900;
        padding: 3px 10px;
        border-radius: 8px;
        font-size: 0.82rem;
        font-weight: 600;
        border: 1px solid rgba(255, 153, 0, 0.25);
    }

    /* Stats Cards */
    .stat-card {
        background: linear-gradient(145deg, #1A1F2E, #151A26);
        border-radius: 14px;
        padding: 1.4rem;
        text-align: center;
        border: 1px solid rgba(255, 153, 0, 0.1);
    }
    .stat-value {
        color: #FF9900;
        font-size: 1.8rem;
        font-weight: 800;
    }
    .stat-label {
        color: #A0AEC0;
        font-size: 0.82rem;
        font-weight: 500;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }

    /* Info Boxes */
    .info-box {
        background: rgba(255, 153, 0, 0.06);
        border: 1px solid rgba(255, 153, 0, 0.18);
        border-radius: 12px;
        padding: 1.2rem;
        margin: 1rem 0;
    }
    .info-box h4 {
        color: #FF9900;
        margin: 0 0 0.5rem;
    }
    .info-box p {
        color: #CBD5E0;
        font-size: 0.92rem;
        margin: 0;
        line-height: 1.7;
    }

    /* Step Cards */
    .step-card {
        background: linear-gradient(145deg, #1A1F2E, #151A26);
        border-radius: 14px;
        padding: 1.4rem;
        margin-bottom: 1rem;
        border: 1px solid rgba(255, 153, 0, 0.1);
    }
    .step-number {
        display: inline-block;
        background: linear-gradient(135deg, #FF9900, #FF6600);
        color: #000;
        width: 32px;
        height: 32px;
        line-height: 32px;
        text-align: center;
        border-radius: 50%;
        font-weight: 700;
        font-size: 0.9rem;
        margin-right: 10px;
    }

    /* Hide Streamlit Branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    header {visibility: hidden;}

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 10px 10px 0 0;
        padding: 10px 24px;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ── Model Loading (Cached) ─────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_recommender() -> ItemBasedCF:
    """Load the pre-computed recommendation model."""
    recommender = ItemBasedCF()

    pickle_path = "models/item_similarity.pkl"
    parquet_path = "models/item_similarity.parquet"

    if os.path.exists(pickle_path):
        recommender.load_model(pickle_path=pickle_path)
    elif os.path.exists(parquet_path):
        recommender.load_model(parquet_path=parquet_path)
    else:
        return None
    return recommender


@st.cache_data(show_spinner=False)
def load_eval_results() -> dict:
    """Load evaluation results if available."""
    path = "models/evaluation_results.csv"
    if os.path.exists(path):
        df = pd.read_csv(path)
        return df.iloc[0].to_dict()
    return None


# ── Hero Banner ─────────────────────────────────────────────────────────────
def render_hero():
    """Render the main hero banner."""
    st.markdown("""
    <div class="hero-banner">
        <h1>🛒 ShopSmart AI</h1>
        <p class="subtitle">
            Intelligent product recommendations powered by Amazon's item-based collaborative filtering algorithm
            — built with Apache Spark for Big Data scalability
        </p>
        <span class="badge">⚡ Processed with PySpark on 25M+ Ratings</span>
    </div>
    """, unsafe_allow_html=True)


# ── Tab 1: Recommendations ─────────────────────────────────────────────────
def render_recommendations_tab(recommender: ItemBasedCF):
    """Render the product recommendations interface."""

    # Sidebar Search
    st.sidebar.markdown("### 🔍 Search Products")
    search_query = st.sidebar.text_input(
        "Find a product",
        placeholder="e.g. Toy Story, Matrix, Forrest Gump",
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")
    top_n = st.sidebar.slider("Number of recommendations", 5, 30, 10)

    st.sidebar.markdown("---")
    st.sidebar.markdown("### 📈 Model Stats")
    model_stats = recommender.get_model_stats()
    st.sidebar.markdown(f"""
    <div class="stat-card" style="text-align: left; padding: 1rem;">
        <p style="color: #A0AEC0; margin: 0.3rem 0;">🏷️ Total Items: <b style="color: #FF9900;">{model_stats['n_items']:,}</b></p>
        <p style="color: #A0AEC0; margin: 0.3rem 0;">🔗 Similarity Pairs: <b style="color: #FF9900;">{model_stats['n_pairs']:,}</b></p>
        <p style="color: #A0AEC0; margin: 0.3rem 0;">📊 Avg Neighbors: <b style="color: #FF9900;">{model_stats['avg_neighbors']}</b></p>
    </div>
    """, unsafe_allow_html=True)

    # Main Content
    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown("### 🏷️ Select a Product")

        selected_item = None

        if search_query:
            results = recommender.search_items(search_query)
            if results:
                options = {
                    f"{r['title']} ({r['genres'].split('|')[0]})": r['item_id']
                    for r in results
                }
                selection = st.selectbox(
                    "Matching products:",
                    list(options.keys()),
                )
                selected_item = options[selection]
            else:
                st.warning("No products found. Try a different search term.")
        else:
            # Show popular items as default
            popular = recommender.get_popular_items(20)
            if popular:
                options = {
                    f"{p['title']}": p['item_id']
                    for p in popular
                }
                selection = st.selectbox(
                    "Popular products:",
                    list(options.keys()),
                )
                selected_item = options[selection]

    with col2:
        if selected_item:
            meta = recommender.item_metadata.get(selected_item, {})
            st.markdown(f"""
            <div class="info-box">
                <h4>📦 Selected Product</h4>
                <p>
                    <b>{meta.get('title', f'Product #{selected_item}')}</b><br>
                    Category: {meta.get('genres', 'General').replace('|', ' • ')}<br>
                    Product ID: #{selected_item}
                </p>
            </div>
            """, unsafe_allow_html=True)

    # ── Recommendations Display ──
    if selected_item:
        st.markdown("---")
        st.markdown("### 🛍️ Customers Who Bought This Also Bought…")

        recommendations = recommender.recommend_for_item(selected_item, top_n=top_n)

        if recommendations:
            # Create a grid layout
            cols = st.columns(2)
            for idx, rec in enumerate(recommendations):
                with cols[idx % 2]:
                    genres_display = rec['genres'].replace('|', ' • ')
                    # Generate a deterministic image placeholder based on item ID
                    img_id = (rec['item_id'] % 1000) + 100
                    st.markdown(f"""
                    <div class="product-card">
                        <div class="product-title">{rec['title']}</div>
                        <div class="product-category">{genres_display}</div>
                        <span class="similarity-score">
                            Similarity: {rec['similarity']:.1%}
                        </span>
                    </div>
                    """, unsafe_allow_html=True)

            # Download as CSV
            st.markdown("---")
            rec_df = pd.DataFrame(recommendations)
            csv_buffer = io.StringIO()
            rec_df.to_csv(csv_buffer, index=False)
            st.download_button(
                label="📥 Download Recommendations as CSV",
                data=csv_buffer.getvalue(),
                file_name="recommendations.csv",
                mime="text/csv",
            )
        else:
            st.info("No recommendations available for this product. It may have limited co-occurrence data.")


# ── Tab 2: How It Works ────────────────────────────────────────────────────
def render_how_it_works_tab():
    """Render the algorithm explanation tab."""

    st.markdown("### 🧮 How Item-Based Collaborative Filtering Works")
    st.markdown("""
    <div class="info-box">
        <h4>The Core Idea</h4>
        <p>
            Instead of finding similar <b>users</b>, Amazon's algorithm finds similar <b>items</b>.
            If many customers who bought Item A also bought Item B, then A and B are similar.
            This is more scalable because items change less frequently than user behavior.
        </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Step-by-Step Process")

    steps = [
        (
            "Build the User-Item Matrix",
            "Create a matrix where rows = users, columns = items, and values = ratings. "
            "With 25M ratings across 160K users × 60K items, this matrix is 99.7% empty (sparse)."
        ),
        (
            "Compute Item Vectors",
            "Each item is represented as a vector of all user ratings. "
            "For example, Toy Story = [5, 0, 3, 4, 0, ...] where each position is a user's rating."
        ),
        (
            "Calculate Cosine Similarity",
            "For every pair of items, compute the cosine of the angle between their rating vectors. "
            "Cosine = 1.0 means identical patterns, 0.0 means no relationship."
        ),
        (
            "Select Top-K Neighbors",
            "For each item, keep only the K most similar items (we use K=50). "
            "This reduces storage from O(n²) to O(n×K)."
        ),
        (
            "Serve Recommendations",
            "When a user selects a product, instantly look up its pre-computed neighbors. "
            "No computation needed at serving time — just a dictionary lookup!"
        ),
    ]

    for i, (title, desc) in enumerate(steps, 1):
        st.markdown(f"""
        <div class="step-card">
            <span class="step-number">{i}</span>
            <b style="color: #FFFFFF;">{title}</b>
            <p style="color: #CBD5E0; font-size: 0.9rem; margin: 0.5rem 0 0 42px; line-height: 1.6;">
                {desc}
            </p>
        </div>
        """, unsafe_allow_html=True)

    # Math section
    st.markdown("#### 📐 The Math")
    st.latex(r"\text{sim}(i, j) = \frac{\vec{r_i} \cdot \vec{r_j}}{||\vec{r_i}|| \times ||\vec{r_j}||} = \frac{\sum_k r_{ki} \cdot r_{kj}}{\sqrt{\sum_k r_{ki}^2} \times \sqrt{\sum_k r_{kj}^2}}")

    st.markdown("""
    Where:
    - **r_ki** = rating of user *k* for item *i*
    - The numerator is the **dot product** (how much ratings align)
    - The denominator **normalizes** by the magnitude of each vector
    - Result is always between **0** (no similarity) and **1** (identical)
    """)

    st.markdown("#### 🔄 Why Item-Based > User-Based?")
    comparison_data = {
        "Aspect": ["Scalability", "Stability", "Serving Speed", "Cold Start"],
        "User-Based CF": [
            "O(users²) × items — slow for many users",
            "User preferences change frequently",
            "Must recompute per request",
            "New users have no history",
        ],
        "Item-Based CF (Amazon)": [
            "O(items²) × users — items << users usually",
            "Item relationships are stable",
            "Pre-compute once, serve instantly",
            "New items can be added incrementally",
        ],
    }
    st.dataframe(pd.DataFrame(comparison_data), width="stretch", hide_index=True)


# ── Tab 3: Big Data Pipeline ───────────────────────────────────────────────
def render_pipeline_tab():
    """Render the Big Data pipeline explanation tab."""

    st.markdown("### ⚡ PySpark Big Data Pipeline")

    st.markdown("""
    <div class="info-box">
        <h4>Why PySpark?</h4>
        <p>
            Computing cosine similarity for 60,000 items means evaluating up to
            <b>1.8 billion item pairs</b>. Pandas would take hours on a single core.
            PySpark distributes this across all CPU cores (or a cluster) using
            map-reduce operations, completing in minutes.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Architecture Diagram
    st.markdown("#### 🏗️ Pipeline Architecture")
    st.code("""
    ┌─────────────────────────────────────────────────────────┐
    │                  SPARK DRIVER PROGRAM                   │
    │                  (spark_pipeline.py)                     │
    ├─────────────────────────────────────────────────────────┤
    │                                                         │
    │  Stage 1: LOAD & PARSE                                  │
    │  ┌──────────┐  ┌──────────┐  ┌──────────┐              │
    │  │Partition 1│  │Partition 2│  │Partition 3│  ...        │
    │  │ CSV Rows  │  │ CSV Rows  │  │ CSV Rows  │             │
    │  └─────┬────┘  └─────┬────┘  └─────┬────┘              │
    │        └──────────────┼──────────────┘                   │
    │                       ▼                                  │
    │  Stage 2: SELF-JOIN (Shuffle)                            │
    │  ┌──────────────────────────────────────┐                │
    │  │ (item_i, item_j) pairs per user     │                │
    │  │ Redistributed by userId across cores │                │
    │  └──────────────────┬───────────────────┘                │
    │                     ▼                                    │
    │  Stage 3: AGGREGATE (Map-Reduce)                         │
    │  ┌──────────────────────────────────────┐                │
    │  │ dot_product = Σ(r_i × r_j)          │                │
    │  │ norm_i = √Σ(r_i²)                   │                │
    │  │ cosine = dot / (norm_i × norm_j)    │                │
    │  └──────────────────┬───────────────────┘                │
    │                     ▼                                    │
    │  Stage 4: TOP-K (Window Function)                        │
    │  ┌──────────────────────────────────────┐                │
    │  │ Keep top-50 neighbors per item       │                │
    │  └──────────────────┬───────────────────┘                │
    │                     ▼                                    │
    │  Output: Parquet + Pickle                                │
    └─────────────────────────────────────────────────────────┘
    """, language=None)

    # Big Data Concepts
    st.markdown("#### 📚 Key Big Data Concepts Used")

    concepts = {
        "Concept": [
            "Lazy Evaluation",
            "Partitioning",
            "Shuffle",
            "Broadcast Join",
            "Catalyst Optimizer",
            "Adaptive Query Execution (AQE)",
            "Kryo Serialization",
            "Parquet Format",
        ],
        "Explanation": [
            "Spark builds a DAG of operations but doesn't execute until an action (count, save) is called",
            "Data is split into chunks processed in parallel — we use all CPU cores",
            "Redistributing data across partitions during joins/aggregations — the most expensive operation",
            "Small DataFrames (like norms) are broadcast to all partitions to avoid shuffle",
            "Spark SQL automatically rewrites queries for optimal execution plans",
            "Dynamically adjusts partition sizes and join strategies at runtime based on actual data statistics",
            "10x faster serialization compared to default Java serialization",
            "Columnar storage with Snappy compression — read only needed columns, skip irrelevant data",
        ],
    }
    st.dataframe(pd.DataFrame(concepts), use_container_width=True, hide_index=True)

    # Scale Comparison
    st.markdown("#### 📊 Scale Comparison")
    scale_data = {
        "Metric": ["Dataset Size", "Processing Time", "Parallelism", "Max Scale"],
        "Pandas (Single Machine)": ["~5M ratings", "~30 min", "1 core", "~10GB RAM"],
        "PySpark (This Project)": ["25M ratings", "~12 min", "All cores", "Petabytes"],
        "Amazon (Production)": ["Billions", "Continuous", "1000+ nodes", "Unlimited"],
    }
    st.dataframe(pd.DataFrame(scale_data), use_container_width=True, hide_index=True)

    st.markdown("""
    <div class="info-box">
        <h4>💡 Try the Spark UI</h4>
        <p>
            While running <code>spark_pipeline.py</code>, visit
            <a href="http://localhost:4040" target="_blank" style="color: #FF9900;">http://localhost:4040</a>
            to see the Spark UI — monitor stages, tasks, shuffles, and the DAG visualization in real-time!
        </p>
    </div>
    """, unsafe_allow_html=True)


# ── Tab 4: Evaluation ──────────────────────────────────────────────────────
def render_evaluation_tab():
    """Render the evaluation metrics tab."""

    st.markdown("### 📊 Model Evaluation")

    eval_results = load_eval_results()

    if eval_results:
        # Metric cards
        cols = st.columns(4)

        metrics = [
            ("Precision@10", eval_results.get("precision@10", 0), "Of recommended items, how many are relevant?"),
            ("Recall@10", eval_results.get("recall@10", 0), "Of relevant items, how many did we recommend?"),
            ("NDCG@10", eval_results.get("ndcg@10", 0), "Are relevant items ranked near the top?"),
            ("Coverage", eval_results.get("coverage", 0), "What % of items can be recommended?"),
        ]

        for col, (name, value, desc) in zip(cols, metrics):
            with col:
                st.markdown(f"""
                <div class="stat-card">
                    <div class="stat-value">{value:.2%}</div>
                    <div class="stat-label">{name}</div>
                    <p style="color: #718096; font-size: 0.72rem; margin-top: 0.5rem;">
                        {desc}
                    </p>
                </div>
                """, unsafe_allow_html=True)

        n_users = eval_results.get("n_users_evaluated", 0)
        st.markdown(f"<p style='color: #718096; font-size: 0.85rem; text-align: center;'>"
                    f"Evaluated on {n_users} sampled users</p>", unsafe_allow_html=True)

    else:
        st.info(
            "No evaluation results found. Run `python spark_pipeline.py --sample` "
            "to generate evaluation metrics."
        )

    # Metric explanations
    st.markdown("---")
    st.markdown("#### 📖 Understanding the Metrics")

    st.markdown("""
    | Metric | Formula | What It Measures | Good Value |
    |--------|---------|-----------------|------------|
    | **Precision@K** | `\\|recommended ∩ relevant\\| / K` | Accuracy of recommendations | > 0.20 |
    | **Recall@K** | `\\|recommended ∩ relevant\\| / \\|relevant\\|` | Completeness of recommendations | > 0.10 |
    | **NDCG@K** | Discounted cumulative gain (normalized) | Ranking quality | > 0.30 |
    | **Coverage** | `\\|unique recommended\\| / \\|all items\\|` | Diversity of recommendations | > 0.50 |
    """)

    st.markdown("""
    <div class="info-box">
        <h4>💡 About Evaluation</h4>
        <p>
            We evaluate using a <b>temporal hold-out</b> approach: for each user,
            the first 70% of their ratings are used to generate recommendations,
            and the last 30% are the "ground truth" we compare against.
            Items rated ≥ 4.0 in the held-out set are considered "relevant."
        </p>
    </div>
    """, unsafe_allow_html=True)


# ── Main App ────────────────────────────────────────────────────────────────
def main():
    """Main application entry point."""

    render_hero()

    # Load model
    with st.spinner("Loading recommendation model..."):
        recommender = load_recommender()

    if recommender is None:
        st.error(
            "⚠️ **Model not found!** Please run the PySpark pipeline first:\n\n"
            "```bash\npython spark_pipeline.py --sample\n```\n\n"
            "This will download sample data and build the recommendation model."
        )
        st.markdown("---")
        render_how_it_works_tab()
        return

    # Tab Navigation
    tab1, tab2, tab3, tab4 = st.tabs([
        "🛍️ Recommendations",
        "🧮 How It Works",
        "⚡ Big Data Pipeline",
        "📊 Evaluation",
    ])

    with tab1:
        render_recommendations_tab(recommender)

    with tab2:
        render_how_it_works_tab()

    with tab3:
        render_pipeline_tab()

    with tab4:
        render_evaluation_tab()


if __name__ == "__main__":
    main()
