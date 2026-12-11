import re

import numpy as np
import pandas as pd
import tldextract

_EXTRACT = tldextract.TLDExtract(suffix_list_urls=())  # bundled list, no network

NUMERIC_NAMES = [
    "url_len", "tld_len", "domain_len", "n_subdomains", "subdomain_len",
    "n_path_segments", "path_len", "query_len", "n_query_params", "n_redirects",
    "url_digit_ratio", "url_special_ratio",
    "domain_digit_ratio", "domain_special_ratio",
    "subdomain_digit_ratio", "subdomain_special_ratio",
    "path_digit_ratio", "path_special_ratio",
    "query_digit_ratio", "query_special_ratio",
    "has_https", "has_http", "multi_tld", "raw_ip",
]
N_COUNT_COLUMNS = 10  # the first 10 columns are lengths/counts and get log1p
N_TLDS = 25

# Labels that are top-level domains or common second-level labels. Two or more
# of them in one host (".com.ru", "paypal.com.evil.ru") is a masking trick.
_TLD_WORDS = {
    "com", "net", "org", "edu", "gov", "co", "info", "biz", "io", "me", "ru",
    "uk", "de", "cn", "br", "jp", "fr", "it", "au", "in", "nl", "xyz", "top",
    "tk", "ml", "ga", "cf", "gq", "us", "ca", "es", "pl", "ir", "kr",
}
_IPV4 = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
_PARTS = re.compile(r"(?s)^([^/?#]*)([^?#]*)(?:\?([^#]*))?")


def _ratios(s):
    if not s:
        return 0.0, 0.0
    digits = sum(c.isdigit() for c in s)
    special = sum(not c.isalnum() for c in s)
    return digits / len(s), special / len(s)


def _host_features(host):
    """Features that depend on the host only (cached per host)."""
    host = host.rsplit("@", 1)[-1]
    host = re.sub(r":\d+$", "", host).lower()
    ext = _EXTRACT(host)
    is_ip = bool(_IPV4.match(host)) or host.startswith("[")
    sub = ext.subdomain
    tld = ext.suffix.rsplit(".", 1)[-1] if ext.suffix else ""
    labels = host.split(".")
    multi = int(sum(lab in _TLD_WORDS for lab in labels) >= 2)
    d_dig, d_spe = _ratios(ext.domain)
    s_dig, s_spe = _ratios(sub)
    return (
        len(tld), len(ext.domain), len(sub.split(".")) if sub else 0, len(sub),
        d_dig, d_spe, s_dig, s_spe, multi, int(is_ip),
    ), tld


def extract(urls):
    """Return (raw numeric features as float32 (n, 20), tld of each URL)."""
    host_cache = {}
    rows, tlds = [], []
    for url in urls:
        m = _PARTS.match(url)
        host, path, query = m.group(1), m.group(2), m.group(3) or ""
        if host not in host_cache:
            host_cache[host] = _host_features(host)
        (tld_len, dom_len, n_sub, sub_len, d_dig, d_spe, s_dig, s_spe, multi, ip), tld = host_cache[host]
        u_dig, u_spe = _ratios(url)
        p_dig, p_spe = _ratios(path)
        q_dig, q_spe = _ratios(query)
        segments = sum(1 for s in path.split("/") if s)
        n_params = len(query.split("&")) if query else 0
        # Static proxy for URL redirects: embedded '//' sequences in the normalised URL.
        n_redirects = url.count("//")
        has_https = int(url.startswith("https://"))
        has_http = int(url.startswith("http://"))
        rows.append((
            len(url), tld_len, dom_len, n_sub, sub_len, segments, len(path), len(query), n_params, n_redirects,
            u_dig, u_spe, d_dig, d_spe, s_dig, s_spe, p_dig, p_spe, q_dig, q_spe,
            has_https, has_http, multi, ip,
        ))
        tlds.append(tld)
    return np.asarray(rows, dtype=np.float32), np.asarray(tlds, dtype=object)


class FeatureSpace:
    """Turns URLs into the standardised 45-column matrix. Fit on train only."""

    def __init__(self, tlds=None, mean=None, std=None):
        self.tlds, self.mean, self.std = tlds, mean, std

    @property
    def names(self):
        return NUMERIC_NAMES + [f"tld={t}" for t in self.tlds]

    def _raw(self, urls):
        numeric, tld_col = extract(urls)
        numeric[:, :N_COUNT_COLUMNS] = np.log1p(numeric[:, :N_COUNT_COLUMNS])
        onehot = (tld_col[:, None] == np.asarray(self.tlds, dtype=object)[None, :]).astype(np.float32)
        return np.hstack([numeric, onehot])

    def fit(self, urls):
        _, tld_col = extract(urls)
        self.tlds = pd.Series(tld_col[tld_col != ""]).value_counts().head(N_TLDS).index.tolist()
        raw = self._raw(urls)
        self.mean = raw.mean(axis=0)
        self.std = np.maximum(raw.std(axis=0), 1e-6)
        return self

    def transform(self, urls):
        return ((self._raw(urls) - self.mean) / self.std).astype(np.float32)

    def state(self):
        return {"tlds": self.tlds, "mean": self.mean, "std": self.std}

    @classmethod
    def from_state(cls, s):
        return cls(s["tlds"], s["mean"], s["std"])
