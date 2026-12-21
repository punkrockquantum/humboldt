# Open core

## Open (this repository, Apache 2.0)

- The gateway: OpenAI-compatible routing, failover, metrics scraping, decision log
- Routing policies, including Humboldt's cache-, load- and network-aware policy
- The fleet simulator, workloads and benchmark harness
- The mock inference server
- The report generator
- Live A/B mode for pilots

Anyone can run Humboldt on their own fleet and check the gain for themselves.

## Commercial (not in this repository)

- **Live performance intelligence.** Measured TTFT, throughput, errors and spare capacity across providers, regions and network paths, fed to the router continuously. One fleet only sees itself; this sees the market.
- **Network path selection.** Choosing between data-centre fabric, private interconnect, dark fibre and public internet per workload, and keeping multi-turn traffic on the path where its context lives.
- **Power-aware placement.** Sending flexible work to the sites where power is cheapest and most available.
- **Capacity exchange.** Matched spillover between providers, with settlement.
- **Managed pilots and support.** Trace replay on the customer's traffic, SLA-backed operation, and integration.
