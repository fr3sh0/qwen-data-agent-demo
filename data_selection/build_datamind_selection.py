from __future__ import annotations

import json
import textwrap
from pathlib import Path


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": textwrap.dedent(text).strip() + "\n"}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": textwrap.dedent(text).strip() + "\n"}


cells = [
    md(
        """
        # Project 2 Q1(2): DataMind-12K 数据筛选 notebook

        本 notebook 完成：
        1. 数据探索
        2. 质量筛选
        3. 复杂度筛选
        4. 标签化、多样性平衡采样、近重复去除
        5. 导出 `selected_train.jsonl`、`selected_valid.jsonl`、`selection_metadata.jsonl`、`selection_summary.json`
        """
    ),
    md(
        """
        ## 1. 环境与路径

        默认查找 `Q1/Q1_data/datamind_12k.json`，输出写入 `Q1/Q1_outputs/`。
        """
    ),
    code(
        """
        from __future__ import annotations
        import json, math, re, hashlib
        from pathlib import Path
        from collections import Counter, defaultdict

        try:
            from IPython.display import display
        except Exception:
            display = print

        ROOT = Path.cwd()
        DATA_PATH = next((p for p in [ROOT / "Q1" / "Q1_data" / "datamind_12k.json", ROOT / "Q1_data" / "datamind_12k.json", ROOT / "datamind_12k.json"] if p.exists()), ROOT / "Q1" / "Q1_data" / "datamind_12k.json")
        OUT_DIR = (ROOT / "Q1" / "Q1_outputs") if (ROOT / "Q1").exists() else (ROOT / "Q1_outputs")
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        TRAIN_N, VALID_N = 2000, 500
        TOTAL_N = TRAIN_N + VALID_N
        print("DATA_PATH =", DATA_PATH)
        print("OUT_DIR =", OUT_DIR)
        """
    ),
    md(
        """
        ## 2. 数据探索

        查看字段、样本结构、`level` 分布、`filename` 分布和 `messages` 结构。
        """
    ),
    code(
        """
        def load_data(path):
            with Path(path).open("r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                raise TypeError("expected JSON list")
            return data

        def preview(obj, limit=1200):
            s = json.dumps(obj, ensure_ascii=False, indent=2)
            return s if len(s) <= limit else s[:limit] + "\\n... <truncated>"

        def inspect_data(samples, top_n=15):
            print("Total samples:", len(samples))
            field_counter = Counter()
            level_counter = Counter()
            filename_counter = Counter()
            role_counter = Counter()
            msglen_counter = Counter()
            for sample in samples:
                if isinstance(sample, dict):
                    field_counter.update(sample.keys())
                    level_counter.update([str(sample.get("level", "<missing>"))])
                    filename_counter.update([str(sample.get("filename", "<missing>"))])
                    msgs = sample.get("messages")
                    if isinstance(msgs, list):
                        msglen_counter.update([len(msgs)])
                        for msg in msgs:
                            role_counter.update([str(msg.get("role", "<missing>")) if isinstance(msg, dict) else "<non-dict>"])
                    else:
                        msglen_counter.update(["<invalid>"])
            print("\\nFields:")
            for k, v in field_counter.most_common():
                print(f"  {k}: {v}")
            print("\\nLevel distribution:")
            for k, v in level_counter.most_common():
                print(f"  {k}: {v}")
            print(f"\\nTop {top_n} filenames:")
            for k, v in filename_counter.most_common(top_n):
                print(f"  {k}: {v}")
            print("\\nRole distribution:")
            for k, v in role_counter.most_common():
                print(f"  {k}: {v}")
            print("\\nMessage length distribution:")
            for k, v in msglen_counter.most_common(top_n):
                print(f"  {k}: {v}")
            print("\\nFirst sample:")
            print(preview(samples[0], 1800))
            return {
                "fields": dict(field_counter),
                "levels": dict(level_counter),
                "filenames_top": dict(filename_counter.most_common(top_n)),
                "roles": dict(role_counter),
                "message_lengths": dict(msglen_counter),
            }

        raw_samples = load_data(DATA_PATH)
        inspection = inspect_data(raw_samples, top_n=20)
        """
    ),
    md(
        """
        ## 3. 标签、关键词和通用辅助函数
        """
    ),
    code(
        """
        REQUIRED_TASK_TAGS = ["SQL查询", "描述统计", "数据清洗", "分类预测", "回归预测", "可视化", "时间序列", "假设检验", "特征工程", "模型评估", "多步推理", "错误修正"]
        TASK_KEYWORDS = {
            "SQL查询": ["sql", "select ", "join ", "group by", "order by", "execute_sql", "sqlite", "database", "table"],
            "描述统计": ["describe", "summary", "mean", "median", "std", "variance", "correlation", "统计", "均值", "中位数", "分布"],
            "数据清洗": ["missing", "null", "nan", "dropna", "fillna", "duplicate", "outlier", "clean", "preprocess", "缺失", "异常值", "清洗"],
            "分类预测": ["classification", "classifier", "logistic", "randomforestclassifier", "xgboost", "classify", "accuracy", "f1", "分类"],
            "回归预测": ["regression", "regressor", "linearregression", "rmse", "mae", "mse", "r2", "predict", "forecast", "回归", "预测"],
            "可视化": ["plot", "plt.", "matplotlib", "seaborn", "chart", "hist", "scatter", "bar", "visual", "可视化", "图"],
            "时间序列": ["time series", "datetime", "to_datetime", "resample", "rolling", "seasonal", "arima", "timestamp", "时间序列", "日期"],
            "假设检验": ["t-test", "ttest", "chi-square", "chisquare", "anova", "p-value", "pvalue", "hypothesis", "检验", "显著性"],
            "特征工程": ["feature", "encoding", "onehot", "standardscaler", "normalization", "train_test_split", "pipeline", "特征工程", "编码"],
            "模型评估": ["metric", "confusion_matrix", "classification_report", "roc", "auc", "cross_val", "validation", "评估"],
            "多步推理": ["<think>", "<code>", "<interpreter>", "step", "first", "then", "next", "finally", "therefore", "步骤"],
            "错误修正": ["traceback", "error", "exception", "failed", "fix", "retry", "revise", "unexpected", "错误", "修正"],
        }
        TOOL_KEYWORDS = {
            "python": ["```python", "python", "pandas", "numpy", "sklearn", "matplotlib", "seaborn"],
            "pandas": ["pandas", "pd.", "dataframe", "read_csv", "groupby", "merge", "pivot_table"],
            "numpy": ["numpy", "np.", "array", "nanmean", "linalg"],
            "sklearn": ["sklearn", "train_test_split", "randomforest", "logisticregression", "linearregression", "standardscaler"],
            "sql": ["execute_sql", "get_db_info", "select ", "join ", "group by", "sqlite"],
            "visualization": ["matplotlib", "seaborn", "plt.", "plot", "hist", "scatter"],
            "statistics": ["scipy", "statsmodels", "ttest", "anova", "chi2", "p-value"],
            "interpreter": ["<interpreter>", "</interpreter>"],
        }
        COMPLEXITY_KEYWORDS = ["pandas", "numpy", "sklearn", "sql", "groupby", "join", "merge", "classification", "regression", "feature", "encoding", "standardscaler", "hypothesis", "p-value", "t-test", "anova", "chi-square", "cross_val", "confusion_matrix", "roc", "auc", "time series", "rolling", "resample"]
        LEVEL_SCORE = {"easy": 0.5, "simple": 0.8, "medium": 1.5, "moderate": 1.8, "complex": 2.5, "highly complex": 3.0, "difficult": 2.5, "hard": 2.5, "n/a": 1.0, "none": 1.0, "": 1.0}
        TAG_PATTERN = re.compile(r"<(/?)(think|code|answer|interpreter)>", flags=re.I)
        CODE_FENCE_PATTERN = re.compile(r"```(?:python|sql)?\\s*([\\s\\S]*?)```", flags=re.I)
        WORD_PATTERN = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]+|[\\u4e00-\\u9fff]+")

        def get_messages(sample): return sample.get("messages") if isinstance(sample.get("messages"), list) else []
        def message_content(msg): 
            c = msg.get("content", "") if isinstance(msg, dict) else ""
            return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False)
        def role_texts(sample, role): return [message_content(m) for m in get_messages(sample) if str(m.get("role", "")).lower() == role]
        def full_text(sample):
            # Exclude the system prompt. It contains generic protocol keywords that would pollute task/tool tags.
            return "\\n".join(message_content(m) for m in get_messages(sample) if str(m.get("role", "")).lower() != "system")
        def normalize_text(text): return re.sub(r"\\s+", " ", re.sub(r"[^0-9a-zA-Z_\\u4e00-\\u9fff ]+", " ", text.lower())).strip()
        def contains_any(text, kws): 
            t = text.lower()
            return any(k.lower() in t for k in kws)
        def unique_keep_order(items):
            out, seen = [], set()
            for item in items:
                if item not in seen:
                    out.append(item); seen.add(item)
            return out
        """
    ),
    md(
        """
        ## 4. 质量筛选

        检查 `messages` 结构、user/assistant 角色、`<think>` / `<code>` / `<answer>` / `<interpreter>` 轨迹标签、空回复、过短回复、标签损坏与前后不一致。
        """
    ),
    code(
        """
        def validate_sample(sample):
            issues = []
            msgs = get_messages(sample)
            if not msgs:
                issues.append("missing_or_invalid_messages")
            roles = [str(m.get("role", "")).lower() for m in msgs if isinstance(m, dict)]
            has_user = "user" in roles
            has_assistant = "assistant" in roles
            if not has_user: issues.append("missing_user")
            if not has_assistant: issues.append("missing_assistant")
            at = "\\n".join(role_texts(sample, "assistant"))
            ut = "\\n".join(role_texts(sample, "user"))
            all_t = full_text(sample)
            if not at.strip(): issues.append("empty_assistant")
            elif len(normalize_text(at)) < 120: issues.append("assistant_too_short")
            has_think = "<think>" in at.lower()
            has_code = "<code>" in at.lower() or "```python" in at.lower() or "```sql" in at.lower()
            has_answer = "<answer>" in at.lower()
            has_interpreter = "<interpreter>" in all_t.lower()
            if not has_think: issues.append("missing_think_tag")
            if not has_code: issues.append("missing_code_or_code_fence")
            if not has_answer: issues.append("missing_answer_tag")
            counts = Counter((slash, tag.lower()) for slash, tag in TAG_PATTERN.findall(all_t))
            for tag in ["think", "code", "answer", "interpreter"]:
                if counts.get(("", tag), 0) != counts.get(("/", tag), 0):
                    issues.append(f"unbalanced_{tag}_tag")
            if re.search(r"<\\s*(think|code|answer|interpreter)[^>]*$", all_t, flags=re.I):
                issues.append("truncated_tag")
            user_tokens = set(WORD_PATTERN.findall(normalize_text(ut)))
            assistant_tokens = set(WORD_PATTERN.findall(normalize_text(at)))
            overlap_ratio = len(user_tokens & assistant_tokens) / max(1, min(len(user_tokens), 40))
            if user_tokens and overlap_ratio < 0.05:
                issues.append("low_user_assistant_overlap")
            if "traceback" in all_t.lower() or "error" in all_t.lower():
                if not contains_any(at, ["fix", "retry", "revise", "correct", "重新", "修正"]):
                    issues.append("error_without_visible_correction")
            is_valid = not any(x in issues for x in ["missing_or_invalid_messages", "missing_user", "missing_assistant", "empty_assistant"])
            return {"is_valid": is_valid, "issues": issues, "has_user": has_user, "has_assistant": has_assistant, "has_think": has_think, "has_code": has_code, "has_answer": has_answer, "has_interpreter": has_interpreter}

        def score_quality(sample, validation=None):
            validation = validation or validate_sample(sample)
            issues = set(validation["issues"])
            fmt = 5.0
            for issue, p in {"missing_user": 2.0, "missing_assistant": 2.0, "missing_think_tag": 0.7, "missing_code_or_code_fence": 0.8, "missing_answer_tag": 1.0, "unbalanced_think_tag": 0.7, "unbalanced_code_tag": 0.7, "unbalanced_answer_tag": 0.8, "unbalanced_interpreter_tag": 0.4, "truncated_tag": 1.0, "possibly_empty_code": 0.5}.items():
                if issue in issues: fmt -= p
            con = 5.0
            for issue, p in {"assistant_too_short": 1.0, "low_user_assistant_overlap": 0.8, "error_without_visible_correction": 0.8, "empty_assistant": 3.0}.items():
                if issue in issues: con -= p
            traj = 0.0
            if validation["has_think"]: traj += 0.25
            if validation["has_code"]: traj += 0.25
            if validation["has_interpreter"]: traj += 0.20
            if validation["has_answer"]: traj += 0.25
            q = 0.45 * max(0, fmt) + 0.45 * max(0, con) + traj
            if not validation["is_valid"]:
                q = min(q, 2.0)
            return {"quality_score": round(max(0, min(5, q)), 4), "format_score": round(max(0, min(5, fmt)), 4), "consistency_score": round(max(0, min(5, con)), 4)}

        def infer_tags(sample):
            txt = full_text(sample).lower()
            tasks = [t for t, kws in TASK_KEYWORDS.items() if contains_any(txt, kws)]
            tools = [t for t, kws in TOOL_KEYWORDS.items() if contains_any(txt, kws)]
            if txt.count("<think>") >= 2 or txt.count("<interpreter>") >= 1:
                tasks.append("多步推理")
            if ("traceback" in txt or "error" in txt or "exception" in txt) and "错误修正" not in tasks:
                tasks.append("错误修正")
            if "execute_sql" in txt and "SQL查询" not in tasks:
                tasks.append("SQL查询")
            if "```python" in txt and "python" not in tools:
                tools.append("python")
            if "<interpreter>" in txt and "interpreter" not in tools:
                tools.append("interpreter")
            return unique_keep_order(tasks) or ["其他数据分析"], unique_keep_order(tools) or ["unknown"]

        def score_complexity(sample):
            txt = full_text(sample).lower()
            level = str(sample.get("level", "")).strip().lower()
            messages = get_messages(sample)
            level_score = LEVEL_SCORE.get(level, 1.2)
            msg_score = min(2.0, len(messages) / 4.0)
            code_cnt = txt.count("<code>") + txt.count("```python") + txt.count("```sql")
            interp_cnt = txt.count("<interpreter>")
            keyword_hits = sorted({kw for kw in COMPLEXITY_KEYWORDS if kw in txt})
            task_tags, tool_tags = infer_tags(sample)
            c = level_score + msg_score + min(2.0, code_cnt * 0.45) + min(2.0, interp_cnt * 0.35) + min(2.0, len(keyword_hits) * 0.18) + min(2.0, len(task_tags) * 0.18) + min(1.2, len(tool_tags) * 0.18)
            return {"complexity_score": round(c, 4), "level_score": round(level_score, 4), "message_score": round(msg_score, 4), "code_tag_count": code_cnt, "interpreter_count": interp_cnt, "keyword_hits": keyword_hits}

        def annotate_sample(sample):
            v = validate_sample(sample)
            q = score_quality(sample, v)
            c = score_complexity(sample)
            task_tags, tool_tags = infer_tags(sample)
            sel = 0.58 * q["quality_score"] + 0.42 * min(5.0, c["complexity_score"] / 2.2)
            return {"id": sample.get("id"), "filename": sample.get("filename", "<missing>"), "level": sample.get("level", "<missing>"), "messages": sample.get("messages"), "validation": v, **q, **c, "task_tags": task_tags, "tool_tags": tool_tags, "selection_score": round(sel, 4)}

        annotated_samples = [annotate_sample(s) for s in raw_samples]
        print("Annotated:", len(annotated_samples))
        print("Top task tags:", Counter(t for x in annotated_samples for t in x["task_tags"]).most_common(15))
        print("Top tool tags:", Counter(t for x in annotated_samples for t in x["tool_tags"]).most_common(15))
        print("Top issues:", Counter(i for x in annotated_samples for i in x["validation"]["issues"]).most_common(15))
        print("First annotated sample:")
        print(preview({k: v for k, v in annotated_samples[0].items() if k != "messages"}, 1800))
        """
    ),
    md(
        """
        ## 5. 质量阈值过滤
        """
    ),
    code(
        """
        def quality_filter(samples, target_n, min_quality=3.0):
            strict = [x for x in samples if x["validation"]["is_valid"] and x["quality_score"] >= min_quality]
            strict.sort(key=lambda x: (-x["quality_score"], -x["complexity_score"], str(x.get("id"))))
            if len(strict) >= target_n:
                return strict
            relaxed = [x for x in samples if x["validation"]["is_valid"] and 2.0 <= x["quality_score"] < min_quality]
            relaxed.sort(key=lambda x: (-x["quality_score"], -x["complexity_score"], str(x.get("id"))))
            return strict + relaxed

        quality_candidates = quality_filter(annotated_samples, TOTAL_N, 3.0)
        print("quality_candidates =", len(quality_candidates))
        print("quality avg =", round(sum(x["quality_score"] for x in quality_candidates) / len(quality_candidates), 3))
        """
    ),
    md(
        """
        ## 6. 近重复去除
        """
    ),
    code(
        """
        def stable_hash_int(text, bits=64):
            return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "big") & ((1 << bits) - 1)

        def token_shingles(text, n=3, max_shingles=220):
            text = normalize_text(text)
            tokens = WORD_PATTERN.findall(text)
            if len(tokens) >= n:
                shingles = [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]
            else:
                # fallback for very short or mostly symbolic text
                shingles = [text[i:i+8] for i in range(0, min(len(text), 1200), 4)] or ([text] if text else [])
            return shingles[:max_shingles]

        def simhash_text(text, bits=64):
            shingles = token_shingles(text, 3)
            if not shingles:
                return 0
            weights = [0] * bits
            for shingle in shingles:
                h = stable_hash_int(shingle, bits)
                for i in range(bits):
                    weights[i] += 1 if ((h >> i) & 1) else -1
            out = 0
            for i, w in enumerate(weights):
                if w >= 0:
                    out |= (1 << i)
            return out

        def hamming_distance(a, b): return (a ^ b).bit_count()
        def dedup_text(sample): return normalize_text("\\n".join(role_texts(sample, "user")) + "\\n" + "\\n".join(role_texts(sample, "assistant"))[:3000])

        def deduplicate_samples(samples, max_hamming_distance=3, bucket_bits=16):
            ordered = sorted(samples, key=lambda x: (-x["selection_score"], -x["quality_score"], -x["complexity_score"], str(x.get("id"))))
            kept, removed = [], []
            exact_seen = {}
            buckets = defaultdict(list)
            for sample in ordered:
                text = dedup_text(sample)
                exact_key = hashlib.sha1(text.encode("utf-8")).hexdigest()
                if exact_key in exact_seen:
                    item = dict(sample); item["dedup_reason"] = "exact_duplicate"; item["duplicate_of"] = exact_seen[exact_key]; removed.append(item); continue
                sh = simhash_text(text)
                bucket = sh >> (64 - bucket_bits)
                near = None
                for prev_hash, prev_id in buckets[bucket]:
                    if hamming_distance(sh, prev_hash) <= max_hamming_distance:
                        near = prev_id
                        break
                if near is not None:
                    item = dict(sample); item["dedup_reason"] = "near_duplicate"; item["duplicate_of"] = near; removed.append(item); continue
                item = dict(sample); item["simhash"] = sh; item["dedup_reason"] = "kept"
                exact_seen[exact_key] = str(item.get("id"))
                buckets[bucket].append((sh, str(item.get("id"))))
                kept.append(item)
            return kept, removed

        unique_candidates, duplicate_removed = deduplicate_samples(quality_candidates)
        print("unique_candidates =", len(unique_candidates))
        print("duplicate_removed =", len(duplicate_removed))
        print("dup reasons =", Counter(x["dedup_reason"] for x in duplicate_removed))
        """
    ),
    md(
        """
        ## 7. 多样性平衡采样

        先覆盖要求中的任务标签和工具标签，再按分数补足，并对 `filename` 进行限流。
        """
    ),
    code(
        """
        def primary_task_tag(sample):
            # Prefer specific analytical capability tags over broad tags such as SQL and multi-step reasoning.
            priority = ["分类预测", "回归预测", "可视化", "时间序列", "假设检验", "特征工程", "模型评估", "错误修正", "数据清洗", "描述统计", "SQL查询", "多步推理"]
            for tag in priority:
                if tag in sample["task_tags"]:
                    return tag
            return sample["task_tags"][0]

        def can_add(sample, filename_counts, target_n, filename_cap_ratio):
            cap = max(10, math.ceil(target_n * filename_cap_ratio))
            return filename_counts[str(sample.get("filename", "<missing>"))] < cap

        def diversity_aware_select(samples, target_n, filename_cap_ratio=0.08):
            ordered = sorted(samples, key=lambda x: (-x["selection_score"], -x["quality_score"], -x["complexity_score"], str(x.get("id"))))
            selected, selected_ids, filename_counts = [], set(), Counter()
            def add(sample, phase):
                sid = str(sample.get("id"))
                if sid in selected_ids:
                    return False
                item = dict(sample)
                item["selection_phase"] = phase
                selected.append(item)
                selected_ids.add(sid)
                filename_counts.update([str(item.get("filename", "<missing>"))])
                return True
            task_quota = max(20, math.ceil(target_n / max(1, len(REQUIRED_TASK_TAGS)) * 0.45))
            for tag in REQUIRED_TASK_TAGS:
                hit = 0
                for sample in ordered:
                    if len(selected) >= target_n or hit >= task_quota:
                        break
                    if tag in sample["task_tags"] and can_add(sample, filename_counts, target_n, filename_cap_ratio) and add(sample, f"task:{tag}"):
                        hit += 1
            tools = sorted({t for s in ordered for t in s["tool_tags"]})
            tool_quota = max(15, math.ceil(target_n / max(1, len(tools)) * 0.20))
            for tool in tools:
                hit = 0
                for sample in ordered:
                    if len(selected) >= target_n or hit >= tool_quota:
                        break
                    if tool in sample["tool_tags"] and can_add(sample, filename_counts, target_n, filename_cap_ratio) and add(sample, f"tool:{tool}"):
                        hit += 1
            for cap_ratio in [filename_cap_ratio, 0.12, 0.18, 0.30, 1.0]:
                if len(selected) >= target_n:
                    break
                for sample in ordered:
                    if len(selected) >= target_n:
                        break
                    if can_add(sample, filename_counts, target_n, cap_ratio):
                        add(sample, f"score_fill_cap_{cap_ratio}")
            if len(selected) < target_n:
                raise ValueError(f"only selected {len(selected)} / {target_n}")
            return selected[:target_n]

        selected_samples = diversity_aware_select(unique_candidates, TOTAL_N)
        print("selected_samples =", len(selected_samples))
        print("phase counts =", Counter(x["selection_phase"] for x in selected_samples).most_common(15))
        print("task coverage =", Counter(t for x in selected_samples for t in x["task_tags"]).most_common(20))
        print("filename top =", Counter(str(x.get("filename", "<missing>")) for x in selected_samples).most_common(15))
        """
    ),
    md(
        """
        ## 8. 划分训练集与验证集
        """
    ),
    code(
        """
        def evenly_spaced_pick(items, k):
            if k <= 0 or not items:
                return []
            if k >= len(items):
                return list(items)
            picks, used, n = [], set(), len(items)
            for i in range(k):
                idx = min(n - 1, math.floor((i + 0.5) * n / k))
                while idx in used and idx + 1 < n: idx += 1
                while idx in used and idx - 1 >= 0: idx -= 1
                used.add(idx)
                picks.append(items[idx])
            return picks

        def split_train_valid(selected, train_n=2000, valid_n=500):
            groups = defaultdict(list)
            for s in selected:
                groups[primary_task_tag(s)].append(s)
            valid, valid_ids = [], set()
            for tag, items in sorted(groups.items()):
                items = sorted(items, key=lambda x: (-x["selection_score"], -x["complexity_score"], str(x.get("id"))))
                quota = min(len(items), round(len(items) * valid_n / len(selected)))
                for item in evenly_spaced_pick(items, quota):
                    sid = str(item.get("id"))
                    if sid not in valid_ids:
                        valid.append(item); valid_ids.add(sid)
            if len(valid) > valid_n:
                valid = sorted(valid, key=lambda x: (primary_task_tag(x), str(x.get("filename")), -x["selection_score"], str(x.get("id"))))[:valid_n]
                valid_ids = {str(x.get("id")) for x in valid}
            elif len(valid) < valid_n:
                remaining = [x for x in selected if str(x.get("id")) not in valid_ids]
                for item in sorted(remaining, key=lambda x: (-x["selection_score"], str(x.get("id")))):
                    if len(valid) >= valid_n: break
                    valid.append(item); valid_ids.add(str(item.get("id")))
            train = [x for x in selected if str(x.get("id")) not in valid_ids]
            train = sorted(train, key=lambda x: (-x["selection_score"], -x["quality_score"], -x["complexity_score"], str(x.get("id"))))[:train_n]
            train_ids = {str(x.get("id")) for x in train}
            valid = [x for x in valid if str(x.get("id")) not in train_ids][:valid_n]
            if len(valid) < valid_n:
                remaining = [x for x in selected if str(x.get("id")) not in train_ids and str(x.get("id")) not in {str(v.get("id")) for v in valid}]
                valid.extend(remaining[: valid_n - len(valid)])
            return [dict(x, split="train") for x in train[:train_n]], [dict(x, split="valid") for x in valid[:valid_n]]

        train_samples, valid_samples = split_train_valid(selected_samples, TRAIN_N, VALID_N)
        print("train =", len(train_samples), "valid =", len(valid_samples))
        print("overlap =", len({x['id'] for x in train_samples} & {x['id'] for x in valid_samples}))
        print("train task dist =", Counter(primary_task_tag(x) for x in train_samples))
        print("valid task dist =", Counter(primary_task_tag(x) for x in valid_samples))
        """
    ),
    md(
        """
        ## 9. 导出 JSONL 和汇总
        """
    ),
    code(
        """
        def qwen_record(sample):
            return {"id": sample.get("id"), "messages": sample.get("messages", []), "level": sample.get("level"), "filename": sample.get("filename")}

        def metadata_record(sample):
            keys = ["id", "filename", "level", "split", "quality_score", "format_score", "consistency_score", "complexity_score", "selection_score", "task_tags", "tool_tags", "keyword_hits", "code_tag_count", "interpreter_count", "selection_phase", "dedup_reason", "validation"]
            return {k: sample.get(k) for k in keys if k in sample}

        def export_jsonl(records, path):
            path = Path(path)
            with path.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\\n")

        def distribution(samples, field, top_n=None):
            c = Counter(str(x.get(field, "<missing>")) for x in samples)
            return dict(c.most_common(top_n) if top_n else c.most_common())

        def tag_distribution(samples, key):
            return dict(Counter(t for x in samples for t in x.get(key, [])).most_common())

        def export_summary(train_samples, valid_samples, all_annotated, duplicate_removed, path):
            selected = list(train_samples) + list(valid_samples)
            summary = {
                "data_path": str(DATA_PATH),
                "output_dir": str(OUT_DIR),
                "num_raw_samples": len(all_annotated),
                "num_quality_candidates": len(quality_candidates),
                "num_unique_candidates": len(unique_candidates),
                "num_duplicate_removed": len(duplicate_removed),
                "num_selected": len(selected),
                "num_train": len(train_samples),
                "num_valid": len(valid_samples),
                "score_summary": {
                    "train_quality_avg": round(sum(x["quality_score"] for x in train_samples) / max(1, len(train_samples)), 4),
                    "valid_quality_avg": round(sum(x["quality_score"] for x in valid_samples) / max(1, len(valid_samples)), 4),
                    "train_complexity_avg": round(sum(x["complexity_score"] for x in train_samples) / max(1, len(train_samples)), 4),
                    "valid_complexity_avg": round(sum(x["complexity_score"] for x in valid_samples) / max(1, len(valid_samples)), 4),
                },
                "train_level_distribution": distribution(train_samples, "level"),
                "valid_level_distribution": distribution(valid_samples, "level"),
                "train_filename_top20": distribution(train_samples, "filename", 20),
                "valid_filename_top20": distribution(valid_samples, "filename", 20),
                "train_task_tags": tag_distribution(train_samples, "task_tags"),
                "valid_task_tags": tag_distribution(valid_samples, "task_tags"),
                "train_tool_tags": tag_distribution(train_samples, "tool_tags"),
                "valid_tool_tags": tag_distribution(valid_samples, "tool_tags"),
                "validation_issue_top20": dict(Counter(i for x in all_annotated for i in x["validation"]["issues"]).most_common(20)),
                "methods": {
                    "quality_based_filtering": "DEITA-inspired format, consistency and trajectory quality scoring.",
                    "complexity_based_selection": "WizardLM/Evol-Instruct-inspired level, turn count, code, interpreter and keyword scoring.",
                    "diversity_aware_selection": "#InsTag-inspired task/tool tagging, SimHash near-deduplication and balanced sampling.",
                },
            }
            with Path(path).open("w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=2)
            return summary

        train_path = OUT_DIR / "selected_train.jsonl"
        valid_path = OUT_DIR / "selected_valid.jsonl"
        metadata_path = OUT_DIR / "selection_metadata.jsonl"
        summary_path = OUT_DIR / "selection_summary.json"
        export_jsonl([qwen_record(x) for x in train_samples], train_path)
        export_jsonl([qwen_record(x) for x in valid_samples], valid_path)
        export_jsonl([metadata_record(x) for x in train_samples + valid_samples], metadata_path)
        summary = export_summary(train_samples, valid_samples, annotated_samples, duplicate_removed, summary_path)
        print("Exported files:")
        for p in [train_path, valid_path, metadata_path, summary_path]:
            print(" ", p, p.stat().st_size)
        print("Summary keys:", list(summary.keys())[:12])
        """
    ),
    md(
        """
        ## 10. 与 Q1(1) 的对应关系

        - **DEITA** -> `validate_sample` / `score_quality`
        - **WizardLM / Evol-Instruct** -> `score_complexity`
        - **#InsTag** -> `infer_tags` / `deduplicate_samples` / `diversity_aware_select`
        """
    ),
    md(
        """
        ## 11. 如何用于 Q1(3) 训练

        导出的 `selected_train.jsonl` 和 `selected_valid.jsonl` 可以直接作为 Qwen SFT 输入；`selection_metadata.jsonl` 和 `selection_summary.json` 用于报告和可复现记录，不进训练。
        """
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path(__file__).with_name("q1_2_datamind_selection.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Wrote {out} with {len(cells)} cells")
