# Trust and data handling

What Humboldt does with your traffic, where it runs, and how it is protected. The console's **Settings → Trust and data** shows the same facts read live from the running gateway.

## Where it runs

Humboldt runs inside your environment: your cloud account, your data centre, or your Kubernetes cluster. It is open source (Apache 2.0), so your engineers can read every line. There is no Humboldt-hosted service in the request path and no phone-home.

## What happens to a request

1. Your client sends an OpenAI-compatible request to the gateway.
2. The gateway hashes the prompt in fixed-size blocks, picks a server, and forwards the request to that server, which you configured.
3. The response streams straight back to your client.

| | Stored? | Where | For how long |
|---|---|---|---|
| Prompt and response text | **No** | Passed through to your server only | Not kept |
| Prefix hashes (one-way, per block) | Yes | Gateway memory | Until restart, or evicted when full |
| Workflow IDs, if clients send them | Only as a one-way hash, with start time and call count | Gateway memory | Until reported complete, or restart |
| Token counts and timings | Yes | Gateway memory, last 20,000 per policy. During a pilot, also a file beside the config (mode 0600) holding timings and hashed conversation IDs, so a restart does not lose the measurement | Until restart, or until you reset the measurement |
| Routing decisions and reasons | Yes | Gateway memory, last 500 | Until restart |
| Configuration | Yes | YAML file you choose | Until you change it |
| API keys for your endpoints | Yes | Separate file beside the config, readable only by the gateway's user (mode 0600) | Until you delete them |
| Admin password | Only as a PBKDF2-SHA256 hash, 600,000 iterations | File beside the config, mode 0600 | Until changed |

## Where data goes

- **Your inference servers:** the only place prompts go.
- **Optional live public data** (off by default, the Market page): the gateway fetches public statistics from openrouter.ai, api.shadeform.ai and api.carbonintensity.org.uk. It sends nothing about your traffic, only the model names you chose to track and your API key for those services if you saved one.
- Nothing else.

## Data residency

Set per caller region in the console (Routing, "Where callers' data may go") or in config (`data_residency`). The gateway never routes a request to a site its caller's region is not allowed to use, including when it fails over after an error. If no allowed server is healthy, the request fails rather than leaving the region. The simulation results include an EU-only scenario.

## Access control

- **Console and admin API:** one administrator account. The first-run setup needs a one-time code printed in the gateway's log, so whoever reaches the console first cannot claim it.
- **Sessions:** random 256-bit tokens in HttpOnly, SameSite=Strict cookies, ending after 12 hours of inactivity or on restart.
- **Cross-site requests:** changes must carry a console-only header, which blocks forged form posts.
- **Repeated failed sign-ins** are slowed down.
- **Client applications:** name an environment variable in `inference_keys_env` and every `/v1` call needs one of the keys in it. If the variable is empty, calls are refused.
- **Scripts** can use a separate admin token held in an environment variable.
- **Console page headers:** a strict content security policy, no framing, no referrer.

## Safe rollout

- **Shadow mode:** Humboldt decides in parallel and records what it would have done. No traffic is changed.
- **Canary:** a small share of conversations, split by session.
- **Safety switch:** once both sides have enough requests, everything goes back to your current setup automatically if Humboldt's error rate is above the limit, or its p95 time to first token is worse than allowed with 90% confidence (this needs at least 20 conversations per side). **Stop now** does the same by hand.
- **Failover:** a request that fails on one server is retried on another allowed server. A server that answers "too many requests" is skipped for that request without being marked as down.

## Not yet in place

Your security review should know these:

- **Client API keys are off by default.** Set `inference_keys_env` before exposing `/v1`, or keep it on a private network. Keys are shared per gateway: there are no per-tenant keys, limits or cache isolation yet.
- **API keys are protected by file permissions but not encrypted at rest.** Encryption with a key from your secrets manager is planned.
- **Single administrator,** no two-factor sign-in and no single sign-on yet.
- **No audit log of configuration changes yet.** Routing decisions are logged.
- **One gateway process.** Running several for high availability needs shared routing state, which is not built.
- **No penetration test or SOC 2 report** for Humboldt itself.

## Third parties and licences

- **Inside Humboldt:** no third-party services. Python dependencies: FastAPI, Uvicorn, HTTPX, PyYAML. Fonts are embedded (SIL Open Font License).
- **Benchmark data:** the package ships reduced GitHub Copilot (CC BY 4.0) and Mooncake (Apache 2.0) traces, which hold times, token counts and block IDs and no text. Azure, FreeInference and LMCache traces (CC BY 4.0) are downloaded only if you ask.
