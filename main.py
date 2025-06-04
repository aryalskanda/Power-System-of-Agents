import streamlit as st
import pandas as pd
import plotly.express as px
import os
import re
import json
from io import StringIO
from openai import OpenAI
from dotenv import load_dotenv
from typing import Any, Dict

# -------------------------------
# Helper: Create OpenAI client
# -------------------------------
def get_llm_client() -> OpenAI:
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY must be set in environment")
    return OpenAI(api_key=api_key)


# -------------------------------
# 1) Python Worker Function
# -------------------------------
def python_worker(question: str, df: pd.DataFrame, metadata: Dict[str, Any]) -> pd.DataFrame:
    """
    Simulate the class-based PythonWorker.execute(...) logic:
    - Constructs a system/user prompt asking GPT to generate pandas code
      that produces a DataFrame named `result_df`.
    - Extracts the code block from GPT's response, executes it in a sandbox
      (with `df` and `pd` available), and returns the resulting DataFrame.

    Args:
        question: Natural-language question (e.g., "top 5 salaries").
        df:       Pandas DataFrame loaded from the CSV.
        metadata: Optional schema/column info (as a dict).

    Returns:
        result_df: The DataFrame produced by the LLM-generated code.

    Raises:
        ValueError: If the LLM code does not produce a DataFrame named result_df.
    """
    # 1) Build prompt
    cols = list(df.columns)
    system_msg = (
        "You are a Python data scientist. Given a pandas DataFrame `df`, "
        "write Python code to answer the user's question. "
        "The final result must be in a DataFrame named `result_df`. "
        "Assume `pd` is already imported. Return only the code block (no explanation)."
    )

    user_msg = f"Columns: {cols}\nQuestion: {question}\n"
    if metadata:
        user_msg += f"Metadata: {json.dumps(metadata, indent=2)}\n"

    # 2) Call the LLM
    client = get_llm_client()
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user",   "content": user_msg},
        ],
    )
    snippet = resp.choices[0].message.content

    # 3) Extract the Python code block
    match = re.search(r"```python(.*?)```", snippet, re.DOTALL | re.IGNORECASE)
    code = match.group(1).strip() if match else snippet.strip()

    # 4) Execute the generated code in a restricted namespace
    local_ns: Dict[str, Any] = {"df": df.copy(), "pd": pd}
    exec(code, {}, local_ns)

    # 5) Retrieve result_df and validate
    result_df = local_ns.get("result_df")
    if not isinstance(result_df, pd.DataFrame):
        raise ValueError(
            f"Python Worker expected a DataFrame named `result_df` but did not receive one.\n"
            f"Code executed:\n{code}"
        )
    return result_df


# -------------------------------
# 2) Visualizer Worker Function
# -------------------------------
def visualizer_worker(question: str, df: pd.DataFrame, metadata: Dict[str, Any]):
    """
    Simulate the class-based VisualizerWorker.execute(...) logic:
    - Constructs a prompt asking GPT to generate a Plotly Express code block that
      assigns the figure to a variable named `fig`.
    - Extracts & execs that code (with `df`, `pd`, and `px` in scope).
    - Returns the resulting Plotly Figure.

    Args:
        question: Natural-language question.
        df:       Pandas DataFrame.
        metadata: Optional schema/column info.

    Returns:
        fig: A plotly.graph_objs.Figure instance.

    Raises:
        ValueError: If the code does not produce a `fig` object of type Figure.
    """
    # 1) Build prompt
    cols = list(df.columns)
    system_msg = (
        "You are a data visualization expert. Given a DataFrame `df` and a question, "
        "generate Plotly Express code that assigns the figure to a variable named `fig`. "
        "Assume `pd` and `px` are already imported. Return only the code block."
    )
    user_msg = f"Columns: {cols}\nQuestion: {question}\n"
    if metadata:
        user_msg += f"Metadata: {json.dumps(metadata, indent=2)}\n"

    # 2) Call the LLM
    client = get_llm_client()
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user",   "content": user_msg}
        ],
    )
    snippet = resp.choices[0].message.content

    # 3) Extract code block
    match = re.search(r"```python(.*?)```", snippet, re.DOTALL | re.IGNORECASE)
    code = match.group(1).strip() if match else snippet.strip()

    # 4) Execute in a sandbox
    local_ns: Dict[str, Any] = {"df": df.copy(), "pd": pd, "px": px}
    exec(code, {}, local_ns)

    # 5) Retrieve fig and validate
    fig = local_ns.get("fig")
    from plotly.graph_objs import Figure
    if not isinstance(fig, Figure):
        raise ValueError(
            f"Visualizer Worker expected a Plotly Figure named `fig` but did not receive one.\n"
            f"Code executed:\n{code}"
        )
    return fig


# -------------------------------
# 3) Explanation Worker Function
# -------------------------------
def explanation_worker(question: str, df: pd.DataFrame, metadata: Dict[str, Any]) -> str:
    """
    Simulate the class-based ExplanationWorker.execute(...) logic:
    - Takes a head-10 preview of `df` in Markdown.
    - Constructs a prompt asking GPT to write a brief explanation answering `question`
      using that preview and optional metadata.
    - Returns the model's string response under 'explanation'.

    Args:
        question: The user's natural-language prompt.
        df:       Pandas DataFrame to explain.
        metadata: Optional schema/column info.

    Returns:
        A string explanation from the LLM.
    """
    # 1) Build DataFrame preview in markdown
    preview_md = df.head(10).to_markdown()

    # 2) Construct LLM prompt
    system_msg = (
        "You are an expert data analyst. "
        "Given a DataFrame preview and a question, write a brief explanation "
        "that directly answers the question using the data."
    )
    user_msg = f"DataFrame preview (first 10 rows):\n{preview_md}\n\nQuestion: {question}\n"
    if metadata:
        user_msg += f"Metadata: {json.dumps(metadata, indent=2)}\n"

    # 3) Call the LLM
    client = get_llm_client()
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_msg},
            {"role": "user",   "content": user_msg},
        ],
    )
    explanation = resp.choices[0].message.content.strip()
    return explanation



def plan_by_dictatorship(question: str,
                        agent: Dict[str, Any],
                        worker_specs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Ask GPT-4o, under a Dictatorship regime, to select which workers to run,
    in what order, and specify each worker's 'df_source' (either 'original' or
    the name of a previous worker). Returns a dict with keys:
      - 'worker_sequence': [<worker_name>, …]
      - 'parameters': {<worker_name>: {"df_source": <"original" or prior_worker>}, …}

    If the LLM doesn't return valid JSON, fallback to running all workers in default order.
    """
    # 1) Build a catalog listing each worker's backstory, inputs, outputs
    catalog_lines = []
    for name, spec in worker_specs.items():
        back = spec.get("description", "").strip()
        inputs = ", ".join(spec.get("inputs", []))
        outputs = ", ".join(spec.get("outputs", []))
        catalog_lines.append(
            f"- **{name}**\n"
            f"    - backstory: {back}\n"
            f"    - inputs: [{inputs}]\n"
            f"    - outputs: [{outputs}]\n"
        )
    catalog = "\n".join(catalog_lines)

    # 2) System & user prompts
    system_prompt = (
        "You are a planning assistant. Given a question and a list of available workers "
        "(each with backstory, inputs, and outputs), decide:\n"
        "  1) Which workers to run (a subset or all), in execution order.\n"
        "  2) For each worker, whether it should receive the original CSV DataFrame or the "
        "output DataFrame produced by a previous worker.\n"
        "Return *only* a JSON object with two keys:\n"
        "  \"worker_sequence\": [<worker_name>, <worker_name>, …],\n"
        "  \"parameters\": { <worker_name>: {\"df_source\": <\"original\" or prior_worker_name>}, … }\n"
    )

    user_prompt = (
        f"We have these workers:\n{catalog}\n\n"
        f"Question: \"{question}\"\n\n"
        "Return a JSON object exactly like this example:\n"
        "{\n"
        "  \"worker_sequence\": [\"Python Worker\", \"Visualizer Worker\", \"Explanation Worker\"],\n"
        "  \"parameters\": {\n"
        "    \"Python Worker\": {\"df_source\": \"original\"},\n"
        "    \"Visualizer Worker\": {\"df_source\": \"Python Worker\"},\n"
        "    \"Explanation Worker\": {\"df_source\": \"Python Worker\"}\n"
        "  }\n"
        "}\n"
        "Do not wrap the JSON in markdown fences or extra text—return *only* the JSON object.\n"
    )

    # 3) Call the LLM
    client = get_llm_client()
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    )
    content = resp.choices[0].message.content.strip()

    # 4) Extract the raw JSON substring (in case GPT adds stray newlines/spaces)
    try:
        # Find first “{” and last “}”
        start = content.find("{")
        end = content.rfind("}") + 1
        json_str = content[start:end]
        constitution = json.loads(json_str)
    except Exception:
        # If parsing fails, fallback to running all three workers in a naïve order
        # with every worker taking the original DataFrame
        constitution = {
            "worker_sequence": list(worker_specs.keys()),
            "parameters": {
                name: {"df_source": "original"} for name in worker_specs.keys()
            }
        }

    return constitution

# def plan_by_democracy(question: str,
#                       agent: Dict[str, Any],
#                       worker_specs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
#     """
#     Ask GPT-4o, under a Democracy regime, to cast a yes/no vote for each worker
#     on whether it should participate. Returns a dict:
#       {
#         "votes": { <worker_name>: True/False, … },
#         "selected_workers": [ <worker_name>, … ]
#       }
#     If LLM fails to return valid JSON, fall back to selecting all workers.
#     """
#     # 1) Build catalog of workers (name + short description)
#     catalog_lines = []
#     for name, spec in worker_specs.items():
#         desc = spec.get("description", "").strip()
#         catalog_lines.append(f"- **{name}**: {desc}")
#     catalog = "\n".join(catalog_lines)

#     # 2) System & user prompts
#     system_prompt = (
#         "You are a democratic planning assistant. Given a question and a list of available workers "
#         "(each with a short description), each worker should vote yes/no on whether it can meaningfully "
#         "participate in answering the question. Return *only* a JSON object with two keys:\n"
#         "  \"votes\": { <worker_name>: true or false, … },\n"
#         "  \"selected_workers\": [ <worker_name>, … ]  # those with votes=true, in any order.\n"
#         "Do not wrap in markdown fences—return exactly the JSON."
#     )

#     user_prompt = (
#         f"We have these workers:\n{catalog}\n\n"
#         f"Question: \"{question}\"\n\n"
#         "Example of the JSON you should return:\n"
#         "{\n"
#         "  \"votes\": {\n"
#         "    \"Python Worker\": true,\n"
#         "    \"Visualizer Worker\": false,\n"
#         "    \"Explanation Worker\": true\n"
#         "  },\n"
#         "  \"selected_workers\": [\"Python Worker\", \"Explanation Worker\"]\n"
#         "}\n"
#         "Return ONLY that JSON object."
#     )

#     # 3) Call the LLM
#     client = get_llm_client()
#     resp = client.chat.completions.create(
#         model="gpt-4o",
#         messages=[
#             {"role": "system", "content": system_prompt},
#             {"role": "user",   "content": user_prompt},
#         ],
#     )
#     content = resp.choices[0].message.content.strip()

#     # 4) Extract the JSON substring & parse
#     try:
#         start = content.find("{")
#         end = content.rfind("}") + 1
#         json_str = content[start:end]
#         result = json.loads(json_str)

#         votes = result.get("votes", {})
#         sel = result.get("selected_workers", [])

#         # Validate structure
#         if (
#             not isinstance(votes, dict)
#             or not all(k in worker_specs and isinstance(v, bool) for k, v in votes.items())
#             or not isinstance(sel, list)
#             or not all(isinstance(w, str) for w in sel)
#         ):
#             raise ValueError("Invalid structure")
#         # Ensure selected_workers only contains those voted true
#         selected = [w for w in sel if votes.get(w) is True]
#         return {"votes": votes, "selected_workers": selected}

#     except Exception:
#         # Fallback: everyone votes "yes"
#         return {
#             "votes": {name: True for name in worker_specs.keys()},
#             "selected_workers": list(worker_specs.keys())
#         }


def plan_by_democracy(question: str,
                      agent: Dict[str, Any],
                      worker_specs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    For each worker, prompt GPT as if you were *that* worker. Ask:
      “Here is your backstory. Given this question, can you meaningfully contribute?”
    Collect a True/False “vote” per worker. Return:
      {
        "votes": { <worker_name>: True/False, … },
        "selected_workers": [ <worker_name>, … ]  # those with votes=True
      }
    If any individual LLM call fails or returns something other than “yes”/“no”,
    treat it as False. If no one votes True, default to selecting all workers.
    """
    client = get_llm_client()
    votes: Dict[str, bool] = {}
    selected: list[str] = []

    for name, spec in worker_specs.items():
        backstory = spec.get("description", "").strip()

        # 1) System prompt tells the model “you are this worker, here is your backstory…”
        system_msg = (
            f"You are **{name}**.\n\n"
            f"Backstory: {backstory}\n\n"
            "Given the user’s question, you must answer with exactly “yes” or “no” "
            "to indicate whether you can meaningfully contribute. "
            "Do NOT provide any extra text—only “yes” or “no.”"
        )

        # 2) User prompt supplies the question
        user_msg = f"Question: \"{question}\""

        try:
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user",   "content": user_msg},
                ],
            )
            raw = resp.choices[0].message.content.strip().lower()

            # 3) Interpret “yes”/“no”—anything else counts as “no”
            if raw.startswith("yes"):
                votes[name] = True
                selected.append(name)
            else:
                votes[name] = False

        except Exception:
            # In case of any error, treat as a “no” vote
            votes[name] = False

    # 4) If nobody voted “yes,” default to all workers
    if not selected:
        selected = list(worker_specs.keys())
        # Overwrite votes so each becomes True
        votes = {name: True for name in worker_specs.keys()}

    return {"votes": votes, "selected_workers": selected}


def plan_by_technocracy(question: str,
                        agent: Dict[str, Any],
                        worker_specs: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Ask GPT-4o, under a Technocracy regime, to assign an expertise score (0-1)
    to each worker for the given question, and indicate if any co_worker(s)
    are required. Returns a dict:
      {
        "scores": { <worker_name>: <float_score>, … },
        "co_workers": { <worker_name>: [<co_worker_names>], … }
      }
    If LLM response cannot be parsed, fallback to equal scores (1.0) and no co_workers.
    """
    # 1) Build a catalog listing each worker’s backstory, inputs, outputs
    catalog_lines = []
    for name, spec in worker_specs.items():
        back = spec.get("description", "").strip()
        inputs = ", ".join(spec.get("inputs", []))
        outputs = ", ".join(spec.get("outputs", []))
        catalog_lines.append(
            f"- **{name}**\n"
            f"    - backstory: {back}\n"
            f"    - inputs: [{inputs}]\n"
            f"    - outputs: [{outputs}]\n"
        )
    catalog = "\n".join(catalog_lines)

    # 2) System & user prompts
    system_prompt = (
        "You are an expert at assigning expert scores to data-processing workers. "
        "Given a question and a list of available workers (with backstory, inputs, outputs), "
        "for each worker:\n"
        "  1) Assign an expertise score in [0.0,1.0] indicating how well it can handle the question.\n"
        "  2) If this worker cannot function alone, specify which other worker(s) it requires as co-workers.\n"
        "Return *only* a JSON object with two keys:\n"
        "  \"scores\": { <worker_name>: <float_score>, … },\n"
        "  \"co_workers\": { <worker_name>: [<co_worker_name>, …], … }\n"
    )

    user_prompt = (
        f"We have these workers:\n{catalog}\n\n"
        f"Question: \"{question}\"\n\n"
        "Return a JSON exactly like this example:\n"
        "{\n"
        "  \"scores\": {\n"
        "    \"Python Worker\": 0.9,\n"
        "    \"Visualizer Worker\": 0.7,\n"
        "    \"Explanation Worker\": 0.5\n"
        "  },\n"
        "  \"co_workers\": {\n"
        "    \"Python Worker\": [],\n"
        "    \"Visualizer Worker\": [\"Explanation Worker\"],\n"
        "    \"Explanation Worker\": []\n"
        "  }\n"
        "}\n"
        "Do not wrap in markdown fences or extra text—return *only* the JSON object.\n"
    )

    # 3) Call LLM
    client = get_llm_client()
    resp = client.chat.completions.create(
        model="gpt-4o",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user",   "content": user_prompt},
        ],
    )
    content = resp.choices[0].message.content.strip()

    # 4) Extract JSON substring and parse
    try:
        start = content.find("{")
        end = content.rfind("}") + 1
        json_str = content[start:end]
        result = json.loads(json_str)
        # Validate structure
        scores = result.get("scores", {})
        cow = result.get("co_workers", {})
        if (
            not isinstance(scores, dict) or
            not all(isinstance(k, str) and isinstance(v, (int, float)) for k,v in scores.items()) or
            not isinstance(cow, dict) or
            not all(isinstance(k, str) and isinstance(v, list) for k,v in cow.items())
        ):
            raise ValueError("Invalid structure")
        return {"scores": scores, "co_workers": cow}
    except Exception:
        # Fallback: equal score of 1.0, no co-workers
        fallback_scores = {name: 1.0 for name in worker_specs.keys()}
        fallback_co = {name: [] for name in worker_specs.keys()}
        return {"scores": fallback_scores, "co_workers": fallback_co}


# -------------------------------
# Streamlit App
# -------------------------------

# 1) Configure the page layout
st.set_page_config(
    page_title="CSV Agent Demo Setup",
    layout="wide"
)

# -------------------------------
# Sidebar: Agent Settings
# -------------------------------
st.sidebar.header("Agent Settings")
agent_name = st.sidebar.text_input(
    label="Agent Name",
    value="Agent Name",
    placeholder="Enter agent name here"
)
agent_desc = st.sidebar.text_area(
    label="Agent Description",
    value="",
    placeholder="Enter a brief description of this agent"
)

# -------------------------------
# Sidebar: Workers (predefined icons)
# -------------------------------
st.sidebar.subheader("Workers")
workers = {
    "Python Worker": "python.svg",
    "Visualizer Worker": "visualizer.svg",
    "Explanation Worker": "explanation.svg"
}
worker_specs = {
    "Python Worker": {
        "icon": "python.svg",
        "description": "Loads a CSV into a pandas DataFrame using LLM generated pandas code.",
        "inputs":   ["question (string)", "CSV (DataFrame)", "metadata (object, optional)"],
        "outputs":  ["df (DataFrame)"]
    },
    "Visualizer Worker": {
        "icon": "visualizer.svg",
        "description": "Generates a Plotly Express figure from a DataFrame and a question.",
        "inputs":   ["question (string)", "df (DataFrame)", "metadata (object, optional)"],
        "outputs":  ["fig (Figure)"]
    },
    "Explanation Worker": {
        "icon": "explanation.svg",
        "description": "Provides plain language explanations of a pandas DataFrame in relation to a question.",
        "inputs":   ["question (string)", "df (DataFrame)", "metadata (object, optional)"],
        "outputs":  ["explanation (string)"]
    }
}

# Decorator registers this function as a modal dialog
@st.dialog("Python Worker Details", width="large")
def python_worker_dialog():
    """Modal content for Python Worker."""
    spec = worker_specs["Python Worker"]
    if os.path.exists(spec["icon"]):
        st.image(spec["icon"], width=80)
    st.markdown("## Python Worker")
    st.write(spec["description"])

    # Create two columns: left for Inputs, right for Outputs
    inp_col, out_col = st.columns(2)
    with inp_col:
        st.markdown("**Inputs**")
        for inp in spec["inputs"]:
            st.markdown(f"- {inp}")
    with out_col:
        st.markdown("**Outputs**")
        for outp in spec["outputs"]:
            st.markdown(f"- {outp}")

    if st.button("Close"):
        st.rerun()

@st.dialog("Visualizer Worker Details", width="large")
def visualizer_worker_dialog():
    spec = worker_specs["Visualizer Worker"]
    if os.path.exists(spec["icon"]):
        st.image(spec["icon"], width=80)
    st.markdown("## Visualizer Worker")
    st.write(spec["description"])

    inp_col, out_col = st.columns(2)
    with inp_col:
        st.markdown("**Inputs**")
        for inp in spec["inputs"]:
            st.markdown(f"- {inp}")
    with out_col:
        st.markdown("**Outputs**")
        for outp in spec["outputs"]:
            st.markdown(f"- {outp}")

    if st.button("Close"):
        st.rerun()

@st.dialog("Explanation Worker Details", width="large")
def explanation_worker_dialog():
    spec = worker_specs["Explanation Worker"]
    if os.path.exists(spec["icon"]):
        st.image(spec["icon"], width=80)
    st.markdown("## Explanation Worker")
    st.write(spec["description"])

    inp_col, out_col = st.columns(2)
    with inp_col:
        st.markdown("**Inputs**")
        for inp in spec["inputs"]:
            st.markdown(f"- {inp}")
    with out_col:
        st.markdown("**Outputs**")
        for outp in spec["outputs"]:
            st.markdown(f"- {outp}")

    if st.button("Close"):
        st.rerun()


for nicename, spec in worker_specs.items():
    cols = st.sidebar.columns([1, 5, 1])
    # 1) Small icon
    if os.path.exists(spec["icon"]):
        with cols[0]:
            st.image(spec["icon"], width=40)
    # 2) Worker name
    with cols[1]:
        st.markdown(f"**{nicename}**")
    # 3) Info button
    with cols[2]:
        if st.button("ℹ️", key=f"info_{nicename}"):
            # Call the dialog function to open the modal
            if nicename == "Python Worker":
                python_worker_dialog()
            elif nicename == "Visualizer Worker":
                visualizer_worker_dialog()
            else:
                explanation_worker_dialog()

# -------------------------------
# Sidebar: File Uploader
# -------------------------------
st.sidebar.header("CSV File")
uploaded_file = st.sidebar.file_uploader(
    label="Upload CSV",
    type=["csv"]
)

# When a new file is uploaded, clear previous metadata
if "metadata_json" in st.session_state and not uploaded_file:
    st.session_state.pop("metadata_json")

# -------------------------------
# Main Area: Display Agent Info
# -------------------------------
if agent_name:
    st.title(agent_name)
else:
    st.title("_(No Agent Name provided)_")

if agent_desc:
    st.write(agent_desc)
else:
    st.write("_(No Agent Description provided)_")

# -------------------------------
# Handle CSV Upload & Metadata
# -------------------------------
if uploaded_file:
    # Load CSV into DataFrame
    df = pd.read_csv(uploaded_file)

    # Show that file is received
    st.subheader("Uploaded File")
    st.write(uploaded_file.name)

    # If metadata not yet generated, run LLM call
    if "metadata_json" not in st.session_state:
        # Disable inputs by showing spinner
        with st.spinner("Generating metadata via LLM…"):
            # 1) Build DataFrame info string
            buffer = StringIO()
            df.info(buf=buffer)
            info_string = buffer.getvalue()

            # 2) Build markdown for DataFrame head
            df_head_md = df.head().to_markdown()

            # 3) Construct LLM prompt
            system_msg = (
                "You are a helpful assistant tasked with generating metadata for a dataset "
                "based on its structure, sample rows, and statistics. Analyze the provided "
                "DataFrame information (columns, types, non-null counts), sample rows, and "
                "descriptive statistics. Generate a JSON object with two keys: 'columns' and "
                "'description'. "
                "- The 'columns' key should contain a dictionary where keys are column names "
                "and values are concise, one-sentence descriptions of the column's content and "
                "any notable characteristics. "
                "- The 'description' key should contain a brief, overall description of the dataset. "
                "Infer descriptions based on column names, data types, sample values, and counts. "
                "Return *only* the JSON object."
            )
            user_msg = (
                f"DataFrame Structure and Types:\n{info_string}\n\n"
                f"DataFrame Head (Sample Rows):\n{df_head_md}\n\n"
            )

            # 4) Call OpenAI
            client = get_llm_client()
            resp = client.chat.completions.create(
                model="gpt-4o",
                messages=[
                    {"role": "system", "content": system_msg},
                    {"role": "user", "content": user_msg},
                ]
            )
            snippet = resp.choices[0].message.content

            # 5) Parse JSON from LLM response
            try:
                metadata = json.loads(snippet)
            except json.JSONDecodeError:
                # If the model returned extra text, attempt extraction
                try:
                    # Find the first “{” and last “}”
                    start = snippet.find("{")
                    end = snippet.rfind("}") + 1
                    metadata = json.loads(snippet[start:end])
                except Exception:
                    metadata = {"columns": {}, "description": "Parsing error"}

            # Store in session state
            st.session_state["metadata_json"] = metadata

    # Display metadata in sidebar as editable JSON
    st.sidebar.subheader("Dataset Metadata")

    st.sidebar.subheader("Generated Metadata Preview")
    st.sidebar.json(st.session_state["metadata_json"])

    editable_json_str = json.dumps(st.session_state["metadata_json"], indent=2)
    edited = st.sidebar.text_area(
        label="Metadata (editable JSON)",
        value=editable_json_str,
        height=300
    )

    # If user edits the JSON, attempt to parse and update
    try:
        updated = json.loads(edited)
        st.session_state["metadata_json"] = updated
    except json.JSONDecodeError:
        st.sidebar.error("Invalid JSON format")

    # -------------------------------
    #  Add: Larger Question Text + Collapsible Regime Selector
    # -------------------------------

    # Make the “Enter your question” prompt larger using a markdown header
    st.subheader("Ask a Question About Your CSV")
    user_query = st.text_input(
        label="## Enter your question here",
        placeholder="e.g. 'What are the top 5 salaries?'"
    )

     # Use an expander (collapsed by default) for the power-system choice
    with st.expander("Settings", expanded=False):
        # Inside the expander, show a dropdown (selectbox) instead of radio buttons
        regimes = st.radio(
            label="Choose Power System",
            options=["Dictatorship", "Democracy", "Technocracy"],
            index=0
        )

    ask_button = st.button("Ask")
          
    st.markdown(
        """<hr style="height:5px;border:none;color:#333;background-color:#b2b2b2;" />""",
        unsafe_allow_html=True
    )       

    if ask_button:
        # 1) Show “Agent activated”
        st.success("Agent activated")

        # 2) List participating workers with icon + name
        st.subheader("Participating Workers:")
        cols = st.columns(len(workers))  # create one column per worker
        for idx, (worker_name, icon_file) in enumerate(workers.items()):
            with cols[idx]:
                if os.path.exists(icon_file):
                    st.image(icon_file, width=50)
                st.write(worker_name)

        # 3) Divider line before next steps
        st.markdown(
            """<hr style="height:2px;border:none;color:#333;background-color:#b2b2b2;" />""",
            unsafe_allow_html=True
        )

        agent = {
            "name": agent_name,
            "description": agent_desc,
            "metadata": st.session_state["metadata_json"],
            "df": df,
            "workers": worker_specs,
            "regime": regimes
        }

        # 4) Pause for 2 seconds
        import time
        time.sleep(2)

        # 5) Show selected power system
        st.info(f"The selected power system is **{regimes}**")

        if regimes == "Dictatorship":

            st.write('The Agent is now the Dictator. The Agent will choose the workers.')
            with st.spinner("The Agent is choosing the workers…"):
                constitution = plan_by_dictatorship(user_query, agent, worker_specs)
            
            st.subheader("Selected Workers in Order:")
            for idx, w in enumerate(constitution["worker_sequence"], start=1):
                st.write(f"{idx}. {w}")

        elif regimes == "Democracy":

            st.write("The Agent is now a Democrat. Each worker will vote yes/no…")
            with st.spinner("Collecting votes from each worker…"):
                demo_result = plan_by_democracy(user_query, agent, worker_specs)

            # 1) Display each worker’s vote
            st.subheader("Worker Votes:")
            for name, voted in demo_result["votes"].items():
                verdict = "✅ Yes" if voted else "❌ No"
                st.write(f"- {name}: {verdict}")

            # 2) Show selected list
            sel = demo_result["selected_workers"]
            if sel:
                st.success(f"Selected worker(s): {', '.join(sel)}")
            else:
                st.warning("No one voted “Yes.” Defaulting to all workers.")
                sel = list(worker_specs.keys())

            # 3) Build constitution: run only those who voted “Yes” (in fixed order)
            #    If no one voted “Yes,” sel==all workers already.
            #    We’ll preserve the same worker order as in worker_specs.
            seq = [w for w in worker_specs.keys() if w in sel]

            params = { name: {"df_source": "original"} for name in seq }
            constitution = {
                "worker_sequence": seq,
                "parameters": params
            }

        elif regimes == "Technocracy":
            st.write("The Agent is now a Technocrat. The Agent will score each worker…")
            with st.spinner("Scoring workers by expertise…"):
                tech_result = plan_by_technocracy(user_query, agent, worker_specs)

            # 1) Display raw scores
            st.subheader("Worker Expertise Scores:")
            sorted_scores = sorted(
                tech_result["scores"].items(),
                key=lambda item: item[1],
                reverse=True
            )
            for name, score in sorted_scores:
                st.write(f"- {name}: {score:.2f}")

            # 2) Announce winner
            winner = sorted_scores[0][0]
            st.success(f"Winner: **{winner}** with score {sorted_scores[0][1]:.2f}")

            # 3) Show any required co-workers for the winner
            co_req = tech_result["co_workers"].get(winner, [])
            if co_req:
                st.warning(f"Co-worker(s) required for {winner}: {', '.join(co_req)}")
            else:
                st.info(f"No co-worker needed for {winner}.")

            # 4) Build a constitution: winner first, then its co-workers (if any)
            seq = [winner]
            # Add any co-workers, but avoid duplicates
            for cw in co_req:
                if cw not in seq:
                    seq.append(cw)
            # # If other workers are neither winner nor co_workers, they come later
            # for name in worker_specs.keys():
            #     if name not in seq:
            #         seq.append(name)

            # 5) Build “parameters” so that:
            #    - winner uses df_source="original"
            #    - co_worker(s) use df_source=winner
            #    - any remaining workers use df_source="original"
            params = {}
            for name in seq:
                if name == winner:
                    params[name] = {"df_source": "original"}
                elif name in co_req:
                    params[name] = {"df_source": winner}
                else:
                    params[name] = {"df_source": "original"}

            constitution = {
                "worker_sequence": seq,
                "parameters": params
            }

        else:
            # Placeholder for Democracy/Technocracy; run all in order
            constitution = {
                "worker_sequence": list(worker_specs.keys()),
                "parameters": {
                    name: {"df_source": "original"} for name in worker_specs.keys()
                }
            }
            

        # 6) Simulate building constitution
        st.info("Building Constitution...")
        time.sleep(1)

        # 7) Hard-coded constitution JSON (all three workers in order)

        st.subheader("Constitution (planned order and parameters):")
        st.json(constitution)

         # 2) Execute each worker in sequence, feeding it the correct df
        results: Dict[str, Any] = {}
        intermediate_dfs: Dict[str, pd.DataFrame] = {}  # store each worker’s output DF

        # 8) Pause 1 second before executing workers
        time.sleep(1)

        st.markdown(
            """<hr style="height:2px;border:none;color:#333;background-color:#b2b2b2;" />""",
            unsafe_allow_html=True
        )

        divider = """<hr style="height:2px;border:none;color:#333;background-color:#b2b2b2;" />"""

        for worker_name in constitution["worker_sequence"]:
            params = constitution["parameters"].get(worker_name, {})
            df_source = params.get("df_source", "original")

            # Choose the correct DataFrame to feed into this worker
            if df_source == "original":
                df_input = df
            else:
                df_input = intermediate_dfs.get(df_source, df)

            # 1) Spinner while the worker runs
            with st.spinner(f"Running {worker_name}..."):
                if worker_name == "Python Worker":
                    result_df = python_worker(user_query, df_input, agent.get("metadata"))
                    intermediate_dfs["Python Worker"] = result_df
                    results["python"] = result_df

                elif worker_name == "Visualizer Worker":
                    fig = visualizer_worker(user_query, df_input, agent.get("metadata"))
                    results["visualizer"] = fig

                elif worker_name == "Explanation Worker":
                    text = explanation_worker(user_query, df_input, agent.get("metadata"))
                    results["explanation"] = text

            # 2) Once spinner exits, immediately display this worker’s output
            if worker_name == "Python Worker":
                st.subheader("Python Worker Output (DataFrame):")
                st.dataframe(results["python"].reset_index(drop=True))

            elif worker_name == "Visualizer Worker":
                st.subheader("Visualizer Worker Output (Chart):")
                st.write(results["visualizer"])

            elif worker_name == "Explanation Worker":
                st.subheader("Explanation Worker Output (Text):")
                st.write(results["explanation"])

            # 3) Divider before the next worker
            st.markdown(divider, unsafe_allow_html=True)


else:
    st.info("Upload a CSV file to generate metadata.")


