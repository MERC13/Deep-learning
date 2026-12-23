# Deep-learning

Deep learning and AI engineering projects, from a GPT-2 written in PyTorch to agents that run in the cloud. Each folder stands on its own, with its own README or a commented script.

## Start here

| Project | What it does | Built with |
|---|---|---|
| **[Fantasy football](fantasy-football-extension/)** | Predicts weekly points with a separate transformer for each position, serves them from an API, and shows them on Yahoo and ESPN through a browser extension | PyTorch, FT-Transformer, Flask, Chrome extension |
| **[Research assistant](Agents/research-assistant/)** | Scrapes arXiv, embeds the papers, finds the relevant ones and emails a summary each week from a scheduled AWS container | Pinecone, sentence-transformers, Ollama, AWS ECS, Docker |
| **[Atari DQN](RL-atari/)** | A Deep Q-Network with experience replay, a target network and frame stacking. Beats the human baseline on Breakout and Pong | PyTorch, Gymnasium |
| **[GPT-2](GPT2/)** | GPT-2 in one file: attention, training loop and loading of OpenAI's weights, following Andrej Karpathy's nanoGPT | PyTorch |
| **[Self-improving LLM](learning-LLM/)** | A chat model that asks for feedback and fine-tunes itself on the answers you liked | LoRA, QLoRA, TinyLlama |

## Everything else

| Area | Projects |
|---|---|
| **Agents** | [LangChain and LangGraph patterns](Agents/LangChainAgents/) (ReAct, RAG, multimodal) · [AutoGen multi-agent chat](Agents/AutogenAgents/) |
| **Vision** | [Pneumonia detection from chest X-rays](CNN-xray/) (VGG16 transfer learning) · [GAN on CIFAR-10](gan-test/) |
| **Forecasting** | [Stock forecasting web app](stock-website/) · [LSTM for a single stock](LSTM-stock/) · [Tournament win predictor](rankings-predictor/) |
| **Alignment and interpretability** | [DPO and TransformerLens experiments](mechanistic-interpretability/) |
| **Other models** | [Spiking neural networks](SNN/) · [Q-learning on CartPole](gym-test/) |

## Run a project

```bash
git clone https://github.com/MERC13/Deep-learning.git
cd Deep-learning/RL-atari        # or any other folder
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then follow that folder's README. A few small experiments have no `requirements.txt`; their imports are at the top of the script.

---

By [Jonah Cha](https://github.com/MERC13). See also [my site](https://merc13.github.io/personal-website/).
