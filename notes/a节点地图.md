# a 节点地图（`a_node_item_name_confirm`）

> 一页纸版。看懂这一页，450 行代码就只剩「细节」。
> 文件：`processor/query_processor/nodes/a_node_item_name_confirm.py`

## 0. 一句话

> 把用户口语里提到的商品，在 `kb_item_names` 里对齐成官方名；
> **对得上就答，对不上就问，像但不是就拒**——绝不猜。

## 1. 数据流

```
state {session_id, original_query}
   │
   ├─ step1 取出 + 校验 ────────────► (session_id, original_query)
   ├─ step2 查历史 ─────────────────► history[]          最多 10 条
   ├─ step3 先存本轮 ───────────────► message_id         给 step8 用
   │
   ├─ step4 LLM 抽名 + 改写 ────────► {item_names, rewritten_query}
   │        └ 去空格归一化 ─────────► item_names
   │
   ├─ step5 每个名字去 kb_item_names ─► search_results[{intent, hits:[{名, 分}]}]
   │
   ├─ step6 判分（两把尺） ──────────► confirmed[] / options[]
   │        └ _literal_ratio 字面校验
   │
   ├─ step7 三选一 ─────────────────► (item_names, answer)
   │        确认 → 名, ""    澄清 → [], 反问    查无 → [], 抱歉
   │
   └─ step8 回写 Mongo ─────────────► 无返回（只改本轮那条）
```

## 2. 每步：入 → 出（行号）

| 步 | 行 | 入 | 出 | 记一句 |
|---|---|---|---|---|
| process | 54 | state | state | 只是调用链 + 写 state |
| 1 | 117 | state | session_id, original_query | 取出来顺手验空 |
| 2 | 134 | session_id | history[] | 给 LLM 做「它指的是啥」 |
| 3 | 143 | 原问题 | message_id | 先落库，step8 要回头改它 |
| 4 | 156 | history + 原问题 | 名字 + 改写句 | 一个 LLM 调用干两件事 |
| 5 | 195 | 名字列表 | 带分数的候选 | 每个名字各查一次 |
| 6 | 276 | 候选 | confirmed / options | 分数 + 领先 + 字面对得上 |
| 7 | 364 | 两堆 | 名字 + 话术 | 三结局，answer 非空就短路 |
| 8 | 390 | 全部结果 | — | 只 `$set` 本轮 message_id |

工具函数：`_literal_ratio`（244 行），算两个名字的最长公共子串占比。

## 3. 三条结局（实测输出）

| 结局 | item_names | answer | 触发条件 |
|---|---|---|---|
| 确认 | `["HUAWEIMateBookB5-330"]` | `""` | 分够 + 领先 + 字面对得上 |
| 澄清 | `[]` | 「您是想要咨询如下的产品内容吗：H3CLA2608室内无线网关？请明确一下型号，我再帮您查。」 | 分够但不够领先，或字面对不上 |
| 查无 | `[]` | 「抱歉，未找到相关产品：xxx，请确认产品名称后重试。」 | top1 低于 0.55 |

## 4. 判定规则：为什么要两把尺子

| 常量 | 值 | 含义 |
|---|---|---|
| `CONFIRM_SCORE` | 0.65 | 确认的最低分 |
| `CONFIRM_GAP` | 0.10 | 第一名要比第二名高这么多才算唯一 |
| `LITERAL_RATIO` | 0.6 | 抽取名与官方名的字面重合度下限 |
| `HIGH_SCORE` | 0.85 | 分数极高时，字面可以放宽 |
| `CLARIFY_SCORE` | 0.55 | 低于此分直接「查无」 |
| `MAX_OPTIONS` | 2 | 澄清时最多列两个候选 |
| `OPTION_GAP` | 0.05 | 候选与第一名分差在这个范围内才列 |

**关键**：分数衡量「语义像不像」，字面衡量「是不是同一个商品」。实例——
「迅饶网关」得了 0.7225 分（语义很近），但字面只有 0.50（和 H3C 网关不是同一型号）→ 判「像但不是」，转澄清。只靠分数会**假确认**。

## 5. state 读写清单

```
读：session_id, original_query
写：message_id, history, rewritten_query, item_names, answer
```

> 写 `answer` 只有一种情况：**本轮要被短路**（澄清 / 查无）。
> 确认时写 `answer = ""`，让路由 `if state.get("answer")` 判假，继续走三路检索。

## 6. 与老师原版的差异（5 处，都有理由）

| 处 | 老师版 | 这里 | 为什么 |
|---|---|---|---|
| step1 | `state["session_id"]` | `.get()` + `str()` | 缺键不 KeyError；int 123 查 Mongo 静默失败 |
| step2/3 | 内联一行 | 抽成方法 + 写回 state | step8 和未来的 g 要用 |
| step6 | 0.8 / 0.6 两档 | 0.65 + gap + 字面校验 | 实测 top1 = 0.7826，0.8 会把正确答案打到澄清 |
| step7 | 批量回填历史 item_names | 只改本轮 message_id | 否则第 2 轮会改掉第 1 轮的结论 |
| step8 | 无条件 save user | 有 message_id 才更新 | 幂等 |

## 7. 三种读法

1. **只读 `process`（54~116 行）**：60 行 = 一条 8 步直线，这就是全部业务。
2. **一次钻一个 `_step_`**：只看第一行（入参）和最后一行（return），中间的 `if` 就是这步的业务判断点。
3. **用 `__main__` 三个用例反查**：结果不对，就顺着它走过的 `_step_` 往回查，别通读。

## 8. 三个坑（真踩过）

1. **g 必须透传**：g 实现后第一行要 `if state.get("answer"): return state`，否则会重写澄清话术。
2. **历史串味**：`debug_001` 里堆了多轮消息后，模型会把「这东西」正确指代到上一轮（这是对的），所以测「查无」要用干净 session。
3. **不写 answer 的澄清 = 错误**：澄清必须 `return` 一条 `answer`，否则会掉进三路检索，拿那个「像但不是」的商品去答。

## 9. 下一步（b 节点）

```python
def process(self, state: QueryGraphState) -> QueryGraphState:
    query = state.get("rewritten_query")
    item_names = state.get("item_names") or []
    ...
    return {"embedding_chunks": [...]}
```

`create_hybrid_search_requests(..., expr=...)` 支持按 `item_name` 过滤（`utils/milvus_utils.py:39`）。
