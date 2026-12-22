# Data Agent Demo

A chatbot that answers questions about a ride-sharing database and runs simple ETL jobs, built with [LangGraph](https://langchain-ai.github.io/langgraph/) and OpenAI models.

```
You: How many users are in Halifax?
Agent: There are 1,252 users located in Halifax.

You: And in Vancouver?
Agent: There are 1,239 users located in Vancouver.

Generated SQL:
SELECT COUNT(*) FROM public.users WHERE city = 'Vancouver';
```

## How it works

A router reads each question and sends it to one of two agents, each built with a different LangGraph pattern.

```
START → rewrite_node → router_node ─┬─ "sql" → SQL Analyst ─┐
                                    └─ "etl" → ETL Analyst ─┴→ END
```

- **Rewrite:** uses the chat history to turn follow-ups like *"And in Vancouver?"* into complete questions.
- **Router:** an LLM classifies the question as `sql` or `etl` using structured output.

### SQL Analyst: a workflow

Fixed steps, with a safety check before any query runs.

![SQL Analyst graph](sql_analyst_graph.png)

1. Curate the question
2. Build a prompt with the database schema and sample rows
3. Generate a PostgreSQL query
4. An LLM judge decides whether the query is safe (read-only)
5. Run it, or cancel if it is unsafe
6. Turn the result into a plain-English answer

### ETL Analyst: a ReAct agent

The LLM chooses which tools to call, in a loop, until the job is done.

![ETL Analyst graph](etl_analyst_graph.png)

| Tool | What it does |
|---|---|
| `extract_load_tool` | Downloads JSON from an API and saves it as CSV, JSON or Parquet |
| `transform_load_tool` | Has an LLM write pandas code to transform a file, then runs it |

## Project structure

```
src/data_agent/
├── chat.py              # Terminal chatbot with memory (start here)
├── main.py              # Single-question example
├── feed_db.py           # Creates the tables and loads the sample CSVs
├── agents/
│   ├── data_agent.py    # Router graph that combines both agents
│   ├── sql_analyst.py   # SQL workflow
│   └── etl_analyst.py   # ETL ReAct agent
├── Models/schema.py     # Graph state and structured-output schemas
├── utils/
│   ├── database.py      # PostgreSQL helper
│   ├── etl_tools.py     # Extract, transform and code execution
│   └── llm_pick.py      # Chooses the model for each task
└── data/                # Sample data (synthetic)
```

## Setup

**Requirements:** Python 3.13+, [uv](https://docs.astral.sh/uv/), PostgreSQL, and an OpenAI API key.

1. **Install dependencies**
   ```bash
   uv sync
   ```

2. **Create `src/data_agent/.env`** with your settings:
   ```
   OPENAI_API_KEY=your-openai-key
   host=localhost
   port=5432
   database=postgres
   user=postgres
   password=your-db-password
   ```
   This file is ignored by Git. Never commit it.

3. **Load the sample data** (run from `src/data_agent`, since paths are relative):
   ```bash
   cd src/data_agent
   uv run python feed_db.py
   ```
   This creates five tables and loads about 61,000 rows. Each run empties and reloads them.

4. **Start the chatbot** (from the project root):
   ```bash
   uv run python src/data_agent/chat.py
   ```
   Type `exit` to quit.

## Sample data

Synthetic ride-sharing data for Canadian cities:

| Table | Rows | Contents |
|---|---|---|
| `users` | 10,000 | Riders and drivers |
| `vehicles` | 3,000 | Driver vehicles |
| `rides` | 20,000 | Trips, fares, statuses and cancellations |
| `payments` | 16,073 | Payment amounts and methods |
| `ratings` | 12,000 | Ride ratings and comments |

## Example questions

- What are the different payment methods?
- Which 5 cities have the most users? *(then)* Now only the active ones
- What are the most common cancellation reasons?
- Extract the data from https://pokeapi.co/api/v2/pokemon and save it to data/extract as csv

## Limitations

This is a learning project, not production software.

- **SQL safety relies on an LLM judge.** Use a read-only database user so the database itself blocks changes.
- **The ETL transform tool runs LLM-generated code** with full access to your files. Only use it with trusted input.
- **Chat memory is kept in RAM** and is lost when the program closes.
- **Sample rows from each table are sent to OpenAI** as part of the SQL prompt.
