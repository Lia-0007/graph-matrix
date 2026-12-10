import base64
import heapq
from pathlib import Path
from financial_network import render_financial_network

import streamlit as st

# ------------------------------------------------------------------
# Page config  (sidebar starts hidden; open it with the arrow, top-left)
# ------------------------------------------------------------------
st.set_page_config(
    page_title="Graph Matrix",
    page_icon="🌸",
    layout="wide",
    initial_sidebar_state="collapsed",
)

APP_DIR = Path(__file__).parent
LOGO_PATH = APP_DIR / "assets" / "university_logo.png"
PHOTO_DIR = APP_DIR / "assets" / "photos"
MIME = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}


UNIVERSITY = "President University"
GROUP_NAME = "Discrete Mathematics-Group 6"

MEMBERS = [
    {"name": "Aurelia Clarina Tungarang", "id": "021202600042", "contribution": "Led the team, decided on the design, built the dashboard and GNN menu, testing the code, and deploying the code to Streamlit.", "photo": "aurelia.png"},
    {"name": "Khariry Abdullah", "id": "021202600048", "contribution": "Built the Java City Route Finder menu", "photo": "khariry.png"},
    {"name": "Muhammad Ardhi Ghoniyul Ilmi", "id": "021202600036", "contribution": "Built the Graph Matrix Application menu", "photo": "ardhi.png"},
]

PAGES = ["Dashboard", "Graph Matrix Application", "Java City Route Finder", "Financial Network Simulator"]

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
def logo_html(size: int = 96) -> str:
    """Logo inside a white circle. Falls back to a 'PU' badge if the file is missing."""
    if LOGO_PATH.exists():
        data = base64.b64encode(LOGO_PATH.read_bytes()).decode()
        inner = (
            f'<img src="data:image/png;base64,{data}" '
            f'style="max-width:80%;max-height:80%;object-fit:contain;" alt="logo">'
        )
    else:
        inner = '<span style="font-family:Playfair Display,serif;font-weight:700;font-size:2rem;color:#C9627F;">PU</span>'
    return (
        f'<div style="width:{size}px;height:{size}px;flex-shrink:0;border-radius:50%;background:#fff;'
        'display:flex;align-items:center;justify-content:center;'
        f'box-shadow:0 8px 22px rgba(201,98,127,.25);">{inner}</div>'
    )

def avatar_inner(member: dict) -> str:
    """Photo if the file exists, otherwise the initials."""
    photo = member.get("photo")
    if photo:
        path = PHOTO_DIR / photo
        if path.exists() and path.suffix.lower() in MIME:
            data = base64.b64encode(path.read_bytes()).decode()
            return f'<img src="data:{MIME[path.suffix.lower()]};base64,{data}" alt="{member["name"]}">'
    return initials(member["name"])

def initials(name: str) -> str:
    parts = name.split()
    return (parts[0][0] + parts[1][0]).upper() if len(parts) > 1 else parts[0][:2].upper()


# ------------------------------------------------------------------
# Styling (pastel pink)
# ------------------------------------------------------------------
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&family=Poppins:wght@400;500;600&display=swap');

:root {
  --bg: #FFF5F8;
  --card: #FFFFFF;
  --soft: #FDE8EF;
  --mid: #F7B6CB;
  --deep: #E58BAA;
  --dark: #C9627F;
  --ink: #5A2E3E;
  --ink-soft: #8A5A6B;
}

html, body, [class*="css"], .stApp { font-family: 'Poppins', sans-serif; color: var(--ink); }
.stApp { background: radial-gradient(circle at 90% 0%, #FDE3EC 0%, var(--bg) 45%); }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 3.5rem; max-width: 1150px; }

/* ---------- Sidebar: floating drawer that sits ON TOP of the page ---------- */
[data-testid="stSidebar"] {
  position: fixed; top: 0; left: 0; height: 100vh; z-index: 999990;
  background: linear-gradient(180deg, #FFF0F5 0%, #F9D3E0 100%);
  border-radius: 0 28px 28px 0; overflow: hidden;
  box-shadow: 10px 0 40px rgba(201, 98, 127, .28);
}
[data-testid="stSidebar"] * { color: var(--ink); }
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stExpandSidebarButton"],
[data-testid="stSidebarCollapseButton"] button {
  background: #fff; border-radius: 50%; box-shadow: 0 4px 12px rgba(201,98,127,.25); color: var(--dark);
}
.brand { font-family: 'Playfair Display', serif; font-weight: 700; font-size: 1.3rem; line-height: 1.35; }
.brand small { display: block; font-family: 'Poppins', sans-serif; font-weight: 500; font-size: .7rem;
               letter-spacing: .16em; text-transform: uppercase; color: var(--dark); margin-bottom: .3rem; }
.side-rule { height: 2px; width: 56px; border-radius: 2px; background: var(--deep); margin: 1rem 0 1.4rem; }
.side-foot { font-size: .68rem; letter-spacing: .14em; text-transform: uppercase; color: var(--ink-soft); margin-top: 2.2rem; }
.side-name { font-size: .85rem; margin-top: .35rem; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: .4rem; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: .75rem 1.1rem; border-radius: 999px; width: 100%; cursor: pointer; transition: all .2s;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover { background: rgba(255,255,255,.6); }
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(135deg, #F7B6CB, #E58BAA); box-shadow: 0 6px 16px rgba(229,139,170,.4);
}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) * { color: #fff !important; }
[data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }

/* ---------- Hero banner ---------- */
.hero {
  display: flex; align-items: center; gap: 2rem; padding: 2.2rem 2.6rem; border-radius: 32px;
  background: linear-gradient(120deg, #F9C6D7 0%, #F4A9C0 55%, #E58BAA 100%);
  box-shadow: 0 18px 40px rgba(229,139,170,.35); position: relative; overflow: hidden;
}
.hero::after { content: ""; position: absolute; right: -60px; top: -60px; width: 260px; height: 260px;
               border-radius: 50%; background: rgba(255,255,255,.22); }
.hero::before { content: ""; position: absolute; right: 120px; bottom: -90px; width: 200px; height: 200px;
                border-radius: 50%; background: rgba(255,255,255,.15); }
.hero h1 { font-family: 'Playfair Display', serif; font-weight: 700; font-size: 3.4rem; line-height: 1.05;
           margin: 0; color: #fff; text-shadow: 0 2px 10px rgba(201,98,127,.35); }
.hero .uni { font-size: 1.15rem; font-weight: 600; color: #fff; margin-top: .5rem; letter-spacing: .03em; }
.hero .grp { color: #FFF0F5; font-size: .95rem; margin-top: .15rem; }
.hero-text { position: relative; z-index: 1; }

/* ---------- Welcome ---------- */
.welcome { text-align: center; max-width: 760px; margin: 2.4rem auto 0; }
.welcome h2 { font-family: 'Playfair Display', serif; font-size: 2rem; margin: 0 0 .6rem; }
.welcome p { color: var(--ink-soft); font-size: 1.05rem; margin: 0; }

/* ---------- Section titles ---------- */
.section-title { font-family: 'Playfair Display', serif; font-weight: 700; font-size: 2rem; text-align: center; margin: 3rem 0 .3rem; }
.section-sub { text-align: center; color: var(--ink-soft); margin-bottom: 1.6rem; }
.section-title::after { content: ""; display: block; width: 56px; height: 3px; border-radius: 3px; background: var(--deep); margin: .6rem auto 0; }

/* ---------- Learn tiles ---------- */
.tile { background: var(--card); border-radius: 24px; padding: 1.5rem 1.4rem; height: 100%;
        border: 1px solid #F8D3E0; box-shadow: 0 8px 22px rgba(229,139,170,.14); }
.tile .num { width: 40px; height: 40px; border-radius: 50%; display: flex; align-items: center; justify-content: center;
             font-weight: 600; color: #fff; background: linear-gradient(135deg, #F7B6CB, #E58BAA); margin-bottom: .9rem; }
.tile p { margin: 0; font-size: 1rem; line-height: 1.5; }

/* ---------- Team cards ---------- */
.member { background: var(--card); border-radius: 28px; overflow: hidden; text-align: center; height: 100%;
          border: 1px solid #F8D3E0; box-shadow: 0 10px 28px rgba(229,139,170,.16); transition: all .25s; }
.member:hover { transform: translateY(-6px); box-shadow: 0 18px 38px rgba(229,139,170,.3); }
.member .top { height: 78px; background: linear-gradient(120deg, #F9C6D7, #F4A9C0); }
.member .avatar { width: 92px; height: 92px; margin: -46px auto 0; border-radius: 50%; background: #fff;
                  border: 4px solid #fff; box-shadow: 0 6px 16px rgba(201,98,127,.25);
                  display: flex; align-items: center; justify-content: center;
                  font-family: 'Playfair Display', serif; font-weight: 700; font-size: 1.9rem; color: var(--dark);
                  background-image: linear-gradient(135deg, #FFF 0%, #FDE8EF 100%); }
.member .avatar { overflow: hidden; }
.member .avatar img { width: 100%; height: 100%; object-fit: cover; }
.member .body { padding: 1rem 1.3rem 1.6rem; }
.member .name { font-family: 'Playfair Display', serif; font-weight: 700; font-size: 1.35rem; line-height: 1.25;
                min-height: 3.4rem; display: flex; align-items: center; justify-content: center; }
.member .sid { color: var(--ink-soft); font-size: .85rem; margin: .2rem 0 1rem; }
.chips { display: flex; flex-wrap: wrap; gap: .5rem; justify-content: center; }
.chip { padding: .3rem .9rem; border-radius: 999px; background: var(--soft); border: 1px solid var(--mid);
        font-size: .8rem; font-weight: 500; }
.chip b { color: var(--dark); font-weight: 600; }
.badge { display: inline-block; margin-top: 1rem; padding: .3rem 1.2rem; border-radius: 999px; font-size: .8rem;
         font-weight: 600; color: #fff; background: linear-gradient(135deg, #F7B6CB, #E58BAA); }

/* ---------- Placeholder pages ---------- */
.page-title { font-family: 'Playfair Display', serif; font-weight: 700; font-size: 2.8rem; margin: 0; }
.page-rule { width: 70px; height: 3px; border-radius: 3px; background: var(--deep); margin: .6rem 0 1.6rem; }

@media (max-width: 800px) {
  .hero { flex-direction: column; text-align: center; padding: 2rem 1.4rem; }
  .hero h1 { font-size: 2.4rem; }
}
</style>
""",
    unsafe_allow_html=True,
)

# ------------------------------------------------------------------
# Sidebar (collapsible drawer)
# ------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        '<div class="brand"><small>Final Project</small>Discrete<br>Mathematics</div><div class="side-rule"></div>',
        unsafe_allow_html=True,
    )
    st.radio("Navigation", PAGES, key="page", label_visibility="collapsed")
    st.markdown(
        '<div class="side-foot">Development Team</div>'
        + "".join(f'<div class="side-name">{m["name"]}</div>' for m in MEMBERS),
        unsafe_allow_html=True,
    )


# ------------------------------------------------------------------
# Pages
# ------------------------------------------------------------------
def render_dashboard():
    st.markdown(
        f"""
<div class="hero">
  {logo_html()}
  <div class="hero-text">
    <h1>Graph Matrix</h1>
    <div class="uni">{UNIVERSITY}</div>
    <div class="grp">{GROUP_NAME}</div>
  </div>
</div>

<div class="welcome">
  <h2>Welcome to Our Final Project</h2>
  <p>Graph Theory &amp; Matrix Application. Explore how graphs and matrices work together to model
     connections, calculate paths, and find the shortest route on a map.</p>
</div>

<div class="section-title">⁀➴⌖Project Objectives</div>
""",
        unsafe_allow_html=True,
    )

    learn = [
        "Develop a comprehensive graph theory visualization and analysis tool",
        "Create an interactive matrix application with adjacency matrix features",
        "Build a Java city routing system with Dijkstra's algorithm",
        "Deploy a fully functional web application using streamlit",
    ]
    cols = st.columns(4, gap="large")
    for i, (col, text) in enumerate(zip(cols, learn), start=1):
        with col:
            st.markdown(f'<div class="tile"><div class="num">{i}</div><p>{text}</p></div>', unsafe_allow_html=True)

    st.markdown(
        f'<div class="section-title">ጸTeam Profiles</div>'
        f'<div class="section-sub">Meet the members behind {GROUP_NAME}</div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(3, gap="large")
    for col, m in zip(cols, MEMBERS):
        with col:
            st.markdown(
                f"""
<div class="member">
  <div class="top"></div>
    <div class="avatar">{avatar_inner(m)}</div>
  <div class="body">
    <div class="name">{m['name']}</div>
    <div class="sid">ID: {m['id']}</div>
    <div class="chips">
      <span class="chip">Contribution <b>{m['contribution']}</b></span>
    </div>
    <span class="badge">Active</span>
  </div>
</div>
""",
                unsafe_allow_html=True,
            )


def render_placeholder(title: str, text: str):
    st.markdown(f'<h1 class="page-title">{title}</h1><div class="page-rule"></div>', unsafe_allow_html=True)
    st.info(text)

# ------------------------------------------------------------------
# Graph Matrix Application (Ardhi's section)
# ------------------------------------------------------------------
def render_graph_matrix_app():
    st.markdown(
        '<h1 class="page-title">Graph Matrix Application</h1>'
        '<div class="page-rule"></div>',
        unsafe_allow_html=True,
    )
    st.write(
        "Create a graph by entering its vertices and edges. "
        "The application will generate the graph visualization and its adjacency matrix."
    )

    left, right = st.columns([1, 1], gap="large")
    with left:
        graph_type = st.radio(
            "Graph type",
            ["Undirected Graph", "Directed Graph"],
            horizontal=True,
            key="gm_graph_type",
        )
        vertex_text = st.text_input(
            "Vertices",
            value="A, B, C, D",
            help="Separate vertex names with commas. Example: A, B, C, D",
            key="gm_vertices",
        )
        edge_text = st.text_area(
            "Edges",
            value="A-B\nA-C\nB-D\nC-D",
            height=150,
            help="Enter one edge per line. Use A-B for an undirected edge or A->B for a directed edge.",
            key="gm_edges",
        )

    directed = graph_type == "Directed Graph"
    vertices = [v.strip() for v in vertex_text.split(",") if v.strip()]
    errors = []
    if not vertices:
        errors.append("Please enter at least one vertex.")
    if len(vertices) != len(set(vertices)):
        errors.append("Each vertex must be unique. Duplicate vertex names were found.")

    adjacency = {v: {u: 0 for u in vertices} for v in vertices}
    parsed_edges = []
    for line_number, raw_line in enumerate(edge_text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if "->" in line:
            parts = line.split("->")
        elif "-" in line:
            parts = line.split("-")
        elif "," in line:
            parts = line.split(",")
        else:
            errors.append(f"Line {line_number}: use the format A-B or A->B.")
            continue

        if len(parts) != 2:
            errors.append(f"Line {line_number}: each edge must connect exactly two vertices.")
            continue

        start, end = (part.strip() for part in parts)
        if not start or not end:
            errors.append(f"Line {line_number}: both vertices in an edge are required.")
            continue
        if start not in adjacency or end not in adjacency:
            errors.append(
                f"Line {line_number}: '{start}' or '{end}' is not included in the vertex list."
            )
            continue

        parsed_edges.append((start, end))
        adjacency[start][end] = 1
        if not directed:
            adjacency[end][start] = 1

    if errors:
        for error in errors:
            st.error(error)
        return

    with right:
        st.markdown("#### Graph summary")
        st.metric("Number of vertices", len(vertices))
        st.metric("Number of edges", len(parsed_edges))
        st.caption(
            "An edge is counted once in the summary. "
            "For an undirected graph, each edge is displayed in both directions in the matrix."
        )

    st.markdown("---")
    st.subheader("Graph Visualization")

    graph_keyword = "digraph" if directed else "graph"
    edge_operator = "->" if directed else "--"
    dot_lines = [
        f'{graph_keyword} G {{',
        '  graph [bgcolor="transparent", pad="0.25"];',
        '  node [shape=circle, style=filled, fillcolor="#FDE8EF", color="#C9627F", '
        'fontcolor="#5A2E3E", penwidth=1.5, fontname="Arial"];',
        '  edge [color="#C9627F", penwidth=1.5, arrowsize=0.8];',
    ]
    for vertex in vertices:
        safe_vertex = vertex.replace("\\", "\\\\").replace('"', '\\"')
        dot_lines.append(f'  "{safe_vertex}";')
    for start, end in parsed_edges:
        safe_start = start.replace("\\", "\\\\").replace('"', '\\"')
        safe_end = end.replace("\\", "\\\\").replace('"', '\\"')
        dot_lines.append(f'  "{safe_start}" {edge_operator} "{safe_end}";')
    dot_lines.append("}")
    st.graphviz_chart("\n".join(dot_lines), use_container_width=True)

    st.subheader("Adjacency Matrix")
    st.caption(
        "The value 1 means that an edge exists between two vertices; "
        "0 means that no edge exists."
    )
    matrix_rows = []
    for vertex in vertices:
        row = {"Vertex": vertex}
        row.update(adjacency[vertex])
        matrix_rows.append(row)
    st.dataframe(matrix_rows, hide_index=True, use_container_width=True)

    st.subheader("Vertex Degree")
    degree_rows = []
    for vertex in vertices:
        if directed:
            out_degree = sum(adjacency[vertex].values())
            in_degree = sum(adjacency[u][vertex] for u in vertices)
            degree_rows.append(
                {"Vertex": vertex, "In-degree": in_degree, "Out-degree": out_degree}
            )
        else:
            degree = sum(adjacency[vertex].values())
            if adjacency[vertex][vertex] == 1:
                degree += 1  # A self-loop contributes two to an undirected degree.
            degree_rows.append({"Vertex": vertex, "Degree": degree})
    st.dataframe(degree_rows, hide_index=True, use_container_width=True)

    st.info(
        "Tip: Change the vertices or edges above to experiment with different graphs. "
        "The visualization, adjacency matrix, and degree table update automatically."
    )


# ------------------------------------------------------------------
# Java City Route Finder (interactive Dijkstra demonstration)
# Distances are illustrative sample data, not live road directions.
# ------------------------------------------------------------------
CITY_ROADS = {
    "Jakarta": {"Bogor": 60, "Bandung": 150, "Cirebon": 220},
    "Bogor": {"Bandung": 125},
    "Bandung": {"Cirebon": 130, "Semarang": 360},
    "Cirebon": {"Semarang": 230, "Yogyakarta": 320},
    "Semarang": {"Yogyakarta": 130, "Surakarta": 105},
    "Yogyakarta": {"Surakarta": 65, "Surabaya": 330},
    "Surakarta": {"Surabaya": 260, "Malang": 370},
    "Surabaya": {"Malang": 95},
}


def build_undirected_graph(roads: dict) -> dict:
    """Create an undirected adjacency list from the road data."""
    graph = {city: {} for city in roads}
    for city, neighbors in roads.items():
        for neighbor, distance in neighbors.items():
            graph.setdefault(city, {})[neighbor] = distance
            graph.setdefault(neighbor, {})[city] = distance
    return graph


def dijkstra(graph: dict, start: str, destination: str):
    """Return the shortest distance and route using Dijkstra's algorithm."""
    distances = {city: float("inf") for city in graph}
    previous = {}
    distances[start] = 0
    priority_queue = [(0, start)]

    while priority_queue:
        current_distance, current_city = heapq.heappop(priority_queue)
        if current_distance != distances[current_city]:
            continue
        if current_city == destination:
            break

        for neighbor, weight in graph[current_city].items():
            new_distance = current_distance + weight
            if new_distance < distances[neighbor]:
                distances[neighbor] = new_distance
                previous[neighbor] = current_city
                heapq.heappush(priority_queue, (new_distance, neighbor))

    if distances[destination] == float("inf"):
        return None, []

    route = []
    current = destination
    while current != start:
        route.append(current)
        current = previous[current]
    route.append(start)
    route.reverse()
    return distances[destination], route


def render_java_route_finder():
    st.markdown(
        '<h1 class="page-title">Java City Route Finder</h1>'
        '<div class="page-rule"></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        "Find the shortest route between cities on Java Island using "
        "**Dijkstra’s algorithm**. Choose your starting point and destination below."
    )

    graph = build_undirected_graph(CITY_ROADS)
    cities = sorted(graph.keys())

    left, right = st.columns(2, gap="large")
    with left:
        start_city = st.selectbox("Starting city", cities, index=cities.index("Jakarta"))
    with right:
        destination_options = [city for city in cities if city != start_city]
        default_destination = "Surabaya" if "Surabaya" in destination_options else destination_options[0]
        destination_city = st.selectbox(
            "Destination city",
            destination_options,
            index=destination_options.index(default_destination),
        )

    if st.button("Find Shortest Route", type="primary", use_container_width=True):
        distance, route = dijkstra(graph, start_city, destination_city)
        if route:
            st.success("Shortest route found!")
            metric_col, route_col = st.columns([1, 2], gap="large")
            with metric_col:
                st.metric("Total distance", f"{distance:,} km")
                st.metric("Number of stops", max(len(route) - 1, 0))
            with route_col:
                st.markdown("#### Recommended route")
                st.markdown(" ** → ** ".join(route))
                st.caption(" → ".join(f"{i + 1}. {city}" for i, city in enumerate(route)))

            with st.expander("View road connections used"):
                for first, second in zip(route, route[1:]):
                    km = graph[first][second]
                    st.write(f"**{first} → {second}** · {km} km")
        else:
            st.error("No route is available between these cities.")

    with st.expander("Explore the sample road network"):
        rows = []
        seen = set()
        for city, neighbors in graph.items():
            for neighbor, km in neighbors.items():
                edge = tuple(sorted((city, neighbor)))
                if edge not in seen:
                    seen.add(edge)
                    rows.append({"City A": edge[0], "City B": edge[1], "Distance (km)": km})
        st.dataframe(rows, use_container_width=True, hide_index=True)

    st.caption(
        "Note: The distances are sample values for demonstrating the algorithm. "
        "They are not live GPS distances or real-time traffic estimates."
    )


def render_placeholder(title: str, text: str):
    st.markdown(f'<h1 class="page-title">{title}</h1><div class="page-rule"></div>', unsafe_allow_html=True)
    st.info(text)


# ------------------------------------------------------------------
# Router
# ------------------------------------------------------------------
page = st.session_state.get("page", "Dashboard")
if page == "Dashboard":
    render_dashboard()
elif page == "Graph Matrix Application":
    render_graph_matrix_app()
elif page == "Java City Route Finder":
    render_java_route_finder()
elif page == "Financial Network Simulator":
    render_financial_network()
