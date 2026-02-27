# Agent Orchestration Blueprint: Patterns & Ideas for Implementation

> Extracted from moon-dev-ai-agents — a 48+ agent trading system for Solana.
> Purpose: Document all architecture patterns, design decisions, and ideas so we can implement them in our other trading bot project.

---

## Table of Contents
1. [Orchestration Patterns](#1-orchestration-patterns)
2. [Agent Design Patterns](#2-agent-design-patterns)
3. [LLM Abstraction Layer](#3-llm-abstraction-layer)
4. [Risk Management System](#4-risk-management-system)
5. [Strategy Plugin System](#5-strategy-plugin-system)
6. [Research & Backtest Pipeline](#6-research--backtest-pipeline)
7. [Market Monitoring Agents](#7-market-monitoring-agents)
8. [Data Flow & Inter-Agent Communication](#8-data-flow--inter-agent-communication)
9. [Configuration Architecture](#9-configuration-architecture)
10. [Improvement Opportunities](#10-improvement-opportunities)

---

## 1. Orchestration Patterns

### Pattern: Sequential Agent Loop with Risk-First Execution

The main orchestrator is a simple `while True` loop that runs agents in a fixed order every N minutes. The risk agent **always runs first** — it can close all positions before any trading agent acts.

**Implementation blueprint:**
```python
# Agent toggle dictionary — easy to enable/disable agents
ACTIVE_AGENTS = {
    'risk': True,       # Always first — circuit breaker
    'trading': True,    # LLM market analysis
    'strategy': True,   # Strategy signal evaluation
    'sentiment': False, # Market sentiment
}

# Agents instantiated ONCE at startup, live for entire process
agents = {k: create_agent(k) for k, v in ACTIVE_AGENTS.items() if v}

while True:
    try:
        # Fixed execution order — risk MUST be first
        for agent_name in ['risk', 'trading', 'strategy', 'sentiment']:
            if agent_name in agents:
                agents[agent_name].run()

        sleep(CYCLE_INTERVAL_MINUTES * 60)
    except Exception as e:
        log_error(e)
        sleep(60)  # Brief pause on error, then retry full cycle
```

**Key decisions to make for our project:**
- Sequential vs parallel agent execution (moon-dev uses sequential)
- Error isolation: restart full cycle vs skip failed agent and continue
- Cycle interval: moon-dev uses 15 minutes

### Pattern: Dual Execution Modes

Agents support two execution modes:
1. **Orchestrated** — called by main loop via `.run()`
2. **Standalone** — `python src/agents/X_agent.py` runs independently with its own loop

This is achieved by every agent having both a class with `.run()` and a `if __name__ == "__main__"` block.

---

## 2. Agent Design Patterns

### Pattern: Minimal Base Class

```python
class BaseAgent:
    def __init__(self, agent_type):
        self.type = agent_type
        self.start_time = datetime.now()

    def run(self):
        raise NotImplementedError
```

All agents follow these conventions:
- Each agent is a single file under `src/agents/`
- Files kept under 800 lines — split if longer
- Each agent can run independently (standalone script)
- Agent outputs go to `src/data/{agent_name}/`
- Uses shared config from a central `config.py`
- Uses shared utilities from `nice_funcs.py`

### Pattern: LLM-in-the-Loop Decision Making

Every major trading decision goes through an LLM call. The agent provides structured data, the LLM responds in a strict format:

```
Trading Agent flow:
1. Fetch OHLCV + market data
2. Format into prompt with required response format (first line: BUY/SELL/NOTHING)
3. Send to LLM → parse response → extract action + confidence
4. Execute trade based on LLM decision
```

**Prompt design principles:**
- First line of response must be the action (BUY/SELL/NOTHING) — easy to parse
- Confidence as a percentage (0-100%)
- Required sections: technical analysis, risk factors, reasoning
- Position sizing recommendations included in LLM output

### Pattern: Per-Agent Model Override

Each agent can use a different LLM provider/model. The trading agent uses xAI Grok (2M context), RBI uses GPT-5, risk agent uses DeepSeek. This allows cost/speed optimization per use case.

---

## 3. LLM Abstraction Layer

### Pattern: Factory + Strategy with Singleton

**Architecture to implement:**
```
models/
├── base_model.py       # ABC + ModelResponse dataclass
├── model_factory.py    # Singleton factory
├── claude_model.py     # Each provider is a separate file
├── openai_model.py
├── deepseek_model.py
├── groq_model.py
├── xai_model.py
└── ollama_model.py     # Local models (no API key)
```

**Unified response format:**
```python
@dataclass
class ModelResponse:
    content: str           # The text response
    raw_response: Any      # Original provider-specific response
    model_name: str        # Which model produced this
    usage: Optional[Dict]  # Token counts
```

**Base interface:**
```python
class BaseModel(ABC):
    def __init__(self, api_key, **kwargs):
        self.api_key = api_key
        self.initialize_client(**kwargs)

    @abstractmethod
    def initialize_client(self, **kwargs): pass

    def generate_response(self, system_prompt, user_content,
                          temperature=0.7, max_tokens=None) -> ModelResponse: ...

    @abstractmethod
    def is_available(self) -> bool: pass
```

**Factory auto-discovery:**
```python
class ModelFactory:
    def __init__(self):
        self._models = {}
        # For each provider, check if API key exists in .env
        # If yes, create model instance and call is_available()
        # Store in _models dict

    def get_model(self, model_type, model_name=None):
        # Returns cached model, re-initializes if model_name changed
        ...

# Global singleton created at module import
model_factory = ModelFactory()
```

**API key mapping:**
```python
{
    "claude": "ANTHROPIC_KEY",
    "openai": "OPENAI_KEY",
    "deepseek": "DEEPSEEK_KEY",
    "groq": "GROQ_API_KEY",
    "xai": "GROK_API_KEY",
    # Ollama needs no key (local)
}
```

**Provider-specific handling to be aware of:**
- Claude uses `client.messages.create()` (not chat.completions)
- OpenAI O1/O3 models drop temperature, rename max_tokens
- GPT-5 prefers Responses API over Chat Completions
- Ollama returns raw strings (not ModelResponse) — needs normalization

**Improvement opportunity:** Normalize all providers to return `ModelResponse` (moon-dev's Ollama returns raw strings, which creates caller complexity).

---

## 4. Risk Management System

### Pattern: Circuit Breaker Agent

The risk agent implements hard limits that can force-close all positions:

**Configurable limits:**
```python
MAX_LOSS_USD = 25              # Close all if loss exceeds
MAX_GAIN_USD = 25              # Close all if gain exceeds
MINIMUM_BALANCE_USD = 50       # Safety floor
USE_PERCENTAGE = False         # USD or % mode
MAX_LOSS_PERCENT = 10          # Alternative to USD
MAX_GAIN_PERCENT = 15
CASH_PERCENTAGE = 20           # Minimum cash buffer
MAX_POSITION_PERCENTAGE = 30   # Max per position
```

**Risk check flow:**
```
1. Calculate total portfolio value (sum all token balances)
2. Compare against start_balance:
   - If loss > MAX_LOSS_USD → trigger limit breach
   - If gain > MAX_GAIN_USD → trigger limit breach
   - If balance < MINIMUM_BALANCE_USD → trigger limit breach
3. On breach:
   - If USE_AI_CONFIRMATION = False → immediately close all
   - If USE_AI_CONFIRMATION = True → ask LLM "CLOSE_ALL" or "HOLD_POSITIONS"
4. AI override option: LLM can override breach if confident (90% for loss, 60% for gain)
```

**Position closure:**
- Iterates all holdings
- Filters out EXCLUDED_TOKENS (USDC, SOL)
- Sells in chunks to respect max_usd_order_size
- Logs portfolio value to CSV for historical tracking (every 12 hours)

---

## 5. Strategy Plugin System

### Pattern: Strategy → LLM Gatekeeper → Execution

**Three-layer architecture:**

**Layer 1: Base strategy interface**
```python
class BaseStrategy:
    def __init__(self, name: str):
        self.name = name

    def generate_signals(self) -> dict:
        """Returns: {'token': str, 'signal': float (0-1),
                     'direction': 'BUY'|'SELL'|'NEUTRAL',
                     'metadata': dict}"""
        raise NotImplementedError
```

**Layer 2: Strategy implementations** (e.g., MA crossover)
```python
class SimpleMAStrategy(BaseStrategy):
    def generate_signals(self):
        data = get_ohlcv(token, days=3, timeframe='15m')
        fast_ma = data['close'].rolling(20).mean()
        slow_ma = data['close'].rolling(50).mean()

        if fast_crossed_above_slow:
            return {'token': token, 'signal': 1.0, 'direction': 'BUY', ...}
        elif fast_crossed_below_slow:
            return {'token': token, 'signal': 1.0, 'direction': 'SELL', ...}
```

**Layer 3: Strategy agent as LLM gatekeeper**
```
1. Collect signals from all enabled strategies
2. Fetch current market data for context
3. Send signals + market data to LLM
4. LLM responds: EXECUTE or REJECT for each signal
5. Only execute approved signals
6. Position size = signal_strength * max_position_percentage * portfolio_size
```

**Improvement opportunity:** Moon-dev hardcodes strategy imports. Better approach: dynamic discovery via directory scan or plugin registration.

---

## 6. Research & Backtest Pipeline

### Pattern: Multi-Phase AI Code Generation (RBI Agent)

Converts trading ideas into executable backtest code via 4 sequential AI phases:

```
Input (YouTube URL / PDF / plain text idea)
    ↓
Phase 1: RESEARCH
    - Extract strategy logic: entry/exit rules, indicators, risk management
    - Name the strategy (two unique words)
    - Save: research/{name}_strategy.txt
    ↓
Phase 2: BACKTEST
    - Generate backtesting.py code from research output
    - Strict constraints: use talib for indicators, self.I() wrapper, integer position sizing
    - Save: backtests/{name}_BT.py
    ↓
Phase 3: PACKAGE CHECK
    - Scan for forbidden library imports
    - Replace with manual implementations (e.g., crossover → manual comparison)
    - Save: backtests_package/{name}_PKG.py
    ↓
Phase 4: DEBUG
    - Fix syntax/runtime errors WITHOUT changing strategy logic
    - Save: backtests_final/{name}_BTFinal.py
    ↓
Output: runnable backtest code + HTML chart
```

**Key implementation details:**
- Each phase has its own prompt and can use a different LLM model
- Output from each phase feeds into the next
- All outputs organized by date: `data/rbi/MM_DD_YYYY/`
- Input deduplication via MD5 hashing + processed_ideas.log
- YouTube transcripts via `youtube-transcript-api`
- PDF text via `PyPDF2`
- DeepSeek-R1 output cleaning: strip `<think>...</think>` tags, extract code blocks

### Pattern: Producer-Consumer Strategy Ideation

```
research_agent (producer) → ideas.txt → rbi_agent (consumer)
```

The research agent runs in a continuous loop generating novel strategy ideas (one every ~10 seconds) and appending to `ideas.txt`. The RBI agent reads this file and processes each unprocessed idea.

---

## 7. Market Monitoring Agents

### Pattern: Self-Referential History with Threshold Alerts

Each monitoring agent follows the same pattern:
1. Fetch data from API
2. Append to own history CSV
3. Read own history to calculate changes/trends
4. Alert if threshold exceeded (console + optional voice via OpenAI TTS)

**Implementations to port:**

| Agent | Data Source | Alert Threshold | Voice Alert |
|-------|-----------|----------------|------------|
| Whale (OI) | Open Interest API | 1.31x average change | Yes |
| Liquidation | Liquidation API | Volume spike | Yes |
| Funding | Funding rate API | < -5% or > 20% | Yes |
| Sentiment | Twitter/X (via twikit + BERTweet) | abs(score) > 0.4 | Yes |

### Sentiment Agent Specifics

**NLP approach:** Uses HuggingFace `finiteautomata/bertweet-base-sentiment-analysis` (BERT), NOT an LLM.
- Processes in batches of 8
- Score: `positive_prob - negative_prob` → scale -1 to +1
- Maintains 24-hour rolling history window
- Calculates change between runs

**Twitter collection:**
- Uses `twikit` library with `cookies.json` auth (not official API)
- Patches httpx with randomized browser User-Agent headers
- Spam filtering via IGNORE_LIST (discord, telegram, etc.)
- 30 tweets per run, with pagination

**Voice alerts:**
```python
# OpenAI TTS for important alerts
response = openai.audio.speech.create(
    model="tts-1",
    voice="nova",
    speed=1,
    input=alert_message
)
# Save to temp file → play via afplay (macOS)
```

---

## 8. Data Flow & Inter-Agent Communication

### Pattern: Filesystem as Message Broker

Agents NEVER call each other directly. Communication happens through:

1. **CSV/text files** — write-then-read (publish-subscribe via filesystem)
2. **Shared config** — centralized token lists and settings
3. **Live API/blockchain queries** — real-time state via shared utility functions

### Cross-Agent Pipelines

Only 3 real cross-agent data flows exist:

```
Pipeline 1: Strategy Ideation
  research_agent WRITES → ideas.txt → rbi_agent READS

Pipeline 2: Token Discovery
  sniper_agent WRITES → recent_tokens.csv ──→ solana_agent READS → top_picks.csv
  tx_agent WRITES → recent_transactions.csv ─┘

Pipeline 3: Config as Shared Blackboard
  config.py (MONITORED_TOKENS, EXCLUDED_TOKENS) → read by all agents
```

### Data Directory Structure

```
data/
├── {agent_name}/              # Per-agent output directories
│   └── *.csv
├── rbi/                       # Strategy research pipeline
│   ├── ideas.txt              # research_agent → rbi_agent
│   ├── processed_ideas.log    # Dedup tracking
│   └── MM_DD_YYYY/            # Date-organized outputs
├── coingecko_results/         # Market analysis outputs
├── sentiment/                 # Per-token tweet CSVs
├── sentiment_history.csv      # Rolling 24h sentiment scores
├── oi_history.csv             # Whale agent tracking
├── liquidation_history.csv    # Liquidation tracking
├── funding_history.csv        # Funding rate tracking
├── portfolio_balance.csv      # Risk agent snapshots
└── current_allocation.csv     # Trading agent allocations
```

**Key insight:** 80% of CSV reads are self-referential (agent reads its own history for change detection). Only the 3 pipelines above cross agent boundaries.

---

## 9. Configuration Architecture

### Pattern: Centralized Config Module

Single `config.py` file imported by all agents:

```python
# Token Management
MONITORED_TOKENS = [...]        # Token addresses to trade
EXCLUDED_TOKENS = [USDC, SOL]   # Never sell these

# Position Sizing
usd_size = 25                   # Total portfolio size
max_usd_order_size = 3          # Max per transaction
CASH_PERCENTAGE = 20            # Min USDC buffer
MAX_POSITION_PERCENTAGE = 30    # Max per position

# Risk Management
MAX_LOSS_USD = 25
MAX_GAIN_USD = 25
MINIMUM_BALANCE_USD = 50
USE_AI_CONFIRMATION = True

# AI Settings
AI_MODEL = "claude-3-haiku-20240307"
AI_MAX_TOKENS = 1024
AI_TEMPERATURE = 0.7

# Execution
SLEEP_BETWEEN_RUNS_MINUTES = 15
slippage = 199                  # 1.99% slippage tolerance
PRIORITY_FEE = 100000           # Solana tx fee

# Strategy
ENABLE_STRATEGIES = True
STRATEGY_MIN_CONFIDENCE = 0.7

# Data
DAYSBACK_4_DATA = 3
DATA_TIMEFRAME = '15m'
```

### Environment Variables (`.env`)

```
# Trading APIs
BIRDEYE_API_KEY=
MOONDEV_API_KEY=
COINGECKO_API_KEY=

# AI Services
ANTHROPIC_KEY=
OPENAI_KEY=
DEEPSEEK_KEY=
GROQ_API_KEY=
GROK_API_KEY=
GEMINI_KEY=

# Blockchain
SOLANA_PRIVATE_KEY=
RPC_ENDPOINT=
```

---

## 10. Improvement Opportunities

Things moon-dev does that we could improve on in our implementation:

### Architecture
| Issue | Moon-Dev Approach | Better Approach |
|-------|-------------------|-----------------|
| Agent error isolation | Full cycle restarts on any error | Per-agent try/catch, skip failed agent |
| Strategy loading | Hardcoded imports | Dynamic discovery via directory scan |
| Response normalization | Ollama returns strings, others ModelResponse | Always return ModelResponse |
| LLM in strategy_agent | Hardcoded Anthropic SDK | Use ModelFactory like other agents |
| Model switching | Mutates singleton state | Return new instance, don't cache |
| Agent communication | Filesystem-based, no schema | Consider lightweight message queue or at least schema validation |

### Risk Management
| Issue | Moon-Dev Approach | Better Approach |
|-------|-------------------|-----------------|
| Gain/loss tracking | Uses start_balance from process start | Persist across restarts |
| Portfolio snapshots | Every 12 hours | Configurable, more frequent during volatile markets |
| AI override | Single LLM call | Ensemble of models for high-stakes decisions |

### Data Management
| Issue | Moon-Dev Approach | Better Approach |
|-------|-------------------|-----------------|
| History pruning | Only sentiment does 24h window | All history CSVs should have retention policy |
| Deduplication | Various (MD5, tweet_id) | Unified dedup utility |
| Schema validation | None | Pydantic models for CSV schemas |

### Operations
| Issue | Moon-Dev Approach | Better Approach |
|-------|-------------------|-----------------|
| Logging | Console-only via cprint/termcolor | Add structured file logging |
| Monitoring | Voice alerts | Add webhook/Slack notifications |
| Testing | No test suite | Unit tests for strategies, integration tests for agents |
| Metrics | None | Track agent performance, LLM costs, trade outcomes |

---

## Summary: Core Patterns to Implement

1. **Sequential risk-first orchestrator** with configurable agent toggle
2. **ModelFactory singleton** with unified response format across 6+ LLM providers
3. **Circuit breaker risk agent** with hard limits + optional AI override
4. **Strategy plugin system** with LLM validation gatekeeper
5. **Multi-phase AI code generation** pipeline (research → backtest → package → debug)
6. **Producer-consumer** pattern for strategy idea generation
7. **Self-referential history** pattern for market monitoring agents
8. **Centralized config** module with environment variable separation
9. **Per-agent data directories** with filesystem-based inter-agent communication
10. **Dual execution modes** (orchestrated + standalone) for every agent
