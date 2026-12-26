"""Per-key setup guides and direct official links shown by the 'Help' button on API key fields."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KeyHelpEntry:
    env_key: str
    title: str
    url: str
    url_label: str
    steps: tuple[str, ...]
    note: str = ""
    alt_links: tuple[tuple[str, str], ...] = ()


KEY_HELP: dict[str, KeyHelpEntry] = {
    "HELIUS_API_KEY": KeyHelpEntry(
        env_key="HELIUS_API_KEY",
        title="Helius API Key (Solana RPC — Required)",
        url="https://dashboard.helius.dev",
        url_label="Open Helius Dashboard",
        steps=(
            "Sign up or log in at dashboard.helius.dev (the free tier is enough to start).",
            "Open the 'API Keys' section in the left sidebar (a default key is usually already created for your project).",
            "Click the copy icon next to the key — paste ONLY the key string itself, not the full https:// URL.",
            "Click 'Test Keys Live' below to confirm it returns healthy.",
        ),
        note="Used for Solana balances, transaction submission, and default pre-sign simulation.",
    ),
    "JUPITER_API_KEY": KeyHelpEntry(
        env_key="JUPITER_API_KEY",
        title="Jupiter API Key (Swaps & Metadata — Required)",
        url="https://portal.jup.ag",
        url_label="Open Jupiter Portal",
        steps=(
            "Sign up or log in at portal.jup.ag.",
            "Create a new API key (or copy your existing active key from the API Keys dashboard).",
            "Choose a plan that matches your expected request rate (the starter/free tier works for basic testing).",
            "Paste ONLY the key value into this field (sent as the x-api-key header; never logged).",
        ),
        note="Required for swap quotes, Jupiter Metis-only routes, and token metadata lookups.",
    ),
    "SIGNER_RPC_URL": KeyHelpEntry(
        env_key="SIGNER_RPC_URL",
        title="Second Solana Signer RPC URL (Optional, Recommended for Live)",
        url="https://www.quicknode.com",
        url_label="Open QuickNode",
        steps=(
            "Pick a SECOND Solana RPC provider different from Helius (QuickNode, Alchemy, Triton, or Shyft).",
            "Create a Solana Mainnet endpoint in that provider's dashboard.",
            "Copy the FULL HTTPS endpoint URL (starting with https://..., including any path token).",
            "Paste it here — leave blank to reuse Helius for pre-sign simulation.",
        ),
        note="Separating read and signer RPCs prevents a single provider outage or bad response from misleading pre-sign checks.",
        alt_links=(
            ("Alchemy", "https://dashboard.alchemy.com"),
            ("Triton", "https://triton.one"),
            ("Shyft", "https://shyft.to"),
        ),
    ),
    "SIGNER_RPC_FALLBACK_URLS": KeyHelpEntry(
        env_key="SIGNER_RPC_FALLBACK_URLS",
        title="Signer RPC Fallback URLs (Optional)",
        url="https://www.quicknode.com",
        url_label="Open QuickNode",
        steps=(
            "Create one or more backup Solana Mainnet HTTPS RPC endpoints.",
            "Copy each full https:// endpoint URL.",
            "Paste them here separated by commas with no spaces or quotes (e.g. https://a.example/k1,https://b.example/k2).",
        ),
        note="Automatically tried in order if SIGNER_RPC_URL hits rate limits (429), 503, auth, or network errors.",
        alt_links=(("Alchemy", "https://dashboard.alchemy.com"),),
    ),
    "SOLANA_RPC_FALLBACK_URLS": KeyHelpEntry(
        env_key="SOLANA_RPC_FALLBACK_URLS",
        title="Solana Read RPC Fallback URLs (Optional)",
        url="https://dashboard.alchemy.com",
        url_label="Open Alchemy Dashboard",
        steps=(
            "Create one or more backup Solana Mainnet HTTPS RPC endpoints (separate from Helius if possible).",
            "Copy each full https:// endpoint URL.",
            "Paste them here separated by commas.",
        ),
        note="Used as failover for balance and account reads when the primary Solana RPC fails.",
        alt_links=(("QuickNode", "https://www.quicknode.com"),),
    ),
    "ENVIO_API_TOKEN": KeyHelpEntry(
        env_key="ENVIO_API_TOKEN",
        title="Envio HyperSync API Token (Required for RH & Elysium)",
        url="https://envio.dev/app/api-tokens",
        url_label="Open Envio API Tokens",
        steps=(
            "Only needed if you enable Robinhood Chain (RH_ENABLED=1) or Elysium L2 (ELY_ENABLED=1).",
            "Sign in at envio.dev/app/api-tokens (personal accounts get a free token).",
            "Click to generate a new API token and copy it immediately.",
            "Paste the token string here (sent as a Bearer header; never logged).",
        ),
        note="Public RPCs are far too slow for bulk backfill. This single token and its RPM budget are shared across RH and Elysium.",
    ),
    "ENVIO_HYPERSYNC_RPM": KeyHelpEntry(
        env_key="ENVIO_HYPERSYNC_RPM",
        title="Envio HyperSync RPM Budget (Optional)",
        url="https://envio.dev/pricing/hypersync",
        url_label="View Envio Limits",
        steps=(
            "Leave at the default (40) unless your Envio plan specifies a higher or lower rate limit.",
            "If you enable BOTH Robinhood Chain and Elysium, keep this total within your plan's limit — both chains share it.",
            "Enter a plain positive number (no text or units).",
        ),
    ),
    "ALCHEMY_API_KEY": KeyHelpEntry(
        env_key="ALCHEMY_API_KEY",
        title="Alchemy API Key — Robinhood Chain (Optional)",
        url="https://dashboard.alchemy.com",
        url_label="Open Alchemy Dashboard",
        steps=(
            "Only useful when Robinhood Chain (RH_ENABLED=1) is turned on.",
            "Log in at dashboard.alchemy.com and create a new App on Robinhood Chain (mainnet chain ID 4663).",
            "Open the app's 'API Key' button and copy ONLY the key string (not the full https://... URL).",
            "Paste it here — Alchemy is used ahead of QuickNode for Robinhood Chain transactions.",
        ),
    ),
    "QUICKNODE_RH_API_URL": KeyHelpEntry(
        env_key="QUICKNODE_RH_API_URL",
        title="QuickNode Robinhood Chain Endpoint (Optional)",
        url="https://www.quicknode.com",
        url_label="Open QuickNode",
        steps=(
            "Only useful when Robinhood Chain (RH_ENABLED=1) is turned on.",
            "Create a Robinhood Chain Mainnet (chain ID 4663) endpoint in QuickNode.",
            "Copy the full HTTP Provider URL (https://...) and paste it here.",
        ),
        note="QuickNode Robinhood Chain plans limit eth_getLogs to ~5-block windows — keep ENVIO_API_TOKEN configured for bulk log history.",
    ),
    "ELY_RPC_URL_TX": KeyHelpEntry(
        env_key="ELY_RPC_URL_TX",
        title="Dedicated Elysium L2 Transaction RPC (Optional)",
        url="https://elysium.kinetiq.xyz",
        url_label="Open Elysium Explorer",
        steps=(
            "Only useful when Elysium L2 (ELY_ENABLED=1) is turned on.",
            "Leave blank to use the free default sequencer endpoint (https://rpc.montramarkets.xyz).",
            "If you have a private Elysium (chain ID 99901) HTTPS RPC URL, paste the full https:// URL here.",
        ),
    ),
    "HL_PRIVATE_KEY": KeyHelpEntry(
        env_key="HL_PRIVATE_KEY",
        title="Hyperliquid Delegated API / Agent Wallet Key (Optional)",
        url="https://app.hyperliquid.xyz/API",
        url_label="Open Hyperliquid API Page",
        steps=(
            "Only needed if you enable Hyperliquid live trading (HL_ENABLED=1 and HL_LIVE_ENABLED=1).",
            "Go to app.hyperliquid.xyz/API, connect your wallet, and create a new API / Agent wallet.",
            "Put your MAIN wallet address in HL_WALLET_ADDRESS.",
            "Paste the newly generated AGENT wallet's private key (0x + 64 hex chars) here.",
        ),
        note="SECURITY: NEVER paste your main withdrawal wallet's private key. Always use a delegated API/agent wallet without withdrawal permissions.",
    ),
}
