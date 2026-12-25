> 当前发布版本2026.11.28-r3；精确验证结果和导出状态见根目录CURRENT_STATUS。历史实验与未来缺项仍按各自边界解释。

# 独立开发评价协议 common-pool-dev-v1

本目录落实推荐D02/D03/D04/D08/D09/D23/D24中可以直接实现的部分。原 `code/ivrc/` 和冻结入口保持原样。本协议的结果不能直接替换旧确认表格。

## 明确的实现规则

- 主方法：复用冻结实现的带权P算子、trace和参数启发式；无统计门控，仅在评估探针调用。
- 目标：继续使用当前future event的已见前驱；没有实现未来40步窗口。
- 共同候选池：所有已见节点中，排除trace并满足gap≥h_ref者。**far条件是各方法共同的指标过滤，不会先把整个候选池裁成只有远距节点。**
- 共同预算：至多k项；分数严格大于零才返回；不补满零分项；并列按节点ID升序。随机基线在共同池上生成均匀排列，以正的顺序分数表示。
- 排名后再截断：每种方法先计算完整分数，再统一过滤、排序、截取，避免“先取旧top-k再过滤”漏掉合格候选。
- 一步对照：复用同一个P、trace和lambda，只把L改成1。它与旧raw-weighted one-hop不是同一对照。
- Oracle：`relevance_oracle`只看合格真目标；`decoy_hit_ceiling`只看合格诱饵。都不是在证明语义区分。
- PPR：带权P、alpha=0.85、trace归一化为重启分布；孤立行采用该分布；用NumPy线性方程确定性求解。PPMI使用NumPy完整SVD，无随机SVD后备分支。
- BM25使用当前协议的共同trace作为词查询。以上属于新开发评价规则，不追溯改变旧基线。

PPR转移/重启和孤立节点定义参照[NetworkX官方说明](https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.link_analysis.pagerank_alg.pagerank.html)。本开发实现不调用旧评价器中会吞掉异常的PPR/SVD包装。

## 指标与日志边界

逐探针指标以合格目标集合为分母；日志同时保留原始目标、合格目标、远距目标与覆盖数量，可以追查资格过滤的影响。该口径不等于历史 `metrics.evaluate`，因此没有将新数值写回论文Table3/4。

每个方法区分：`ok`、`empty`（有效空输出）、`error`（失败）。失败的 `metrics/topk` 为null，不记成零命中，也不静默删除；任一方法失败会使流及整个开发运行标为 `incomplete`，CLI返回2。正常计算完成返回0，**不是科学假设通过**。

输出保存原始token、truth/decoy探针、原位置与覆盖后出现位置、图边、trace、候选池、全部合格节点分数、正分排名、top-k、目标/诱饵到trace的最短跳数、环境与源码哈希。旧生成器的桥接覆盖槽位没有被新插桩，仍明确缺失。

`declared_selectivity`只提供已声明匹配集合上的算术；必须有不为空的外部证据引用，并检查目标/诱饵非空、不相交、同池。它不核验科学匹配，不给H2判定。开发runner不自动调用它形成H2结果；所有探针H2均为 `needs_input`。

## 运行

项目根目录：

```powershell
python code/scripts/run_development_protocol.py --name my_new_dev_run --seed0 7 --streams 1 --conditions NULL SIGNAL+ DECOY
```

只接受0–999开发种子。使用原 `Config.smoke()` 大小及旧生成器，每个条件同样的种子；它是评价链路检查，**不是新的竞争控制实验或确认研究**。

输出固定在 `implementation_2026-11-27/runs/<name>/`。运行开始前原子创建新目录；同名目录直接拒绝，失败也保留目录和记录。`RUN.lock`只表示这个开发目录已保留，不宣称全局实验只运行一次。原确认种子和新确认运行入口均禁用，待完整分析/生成方案另定。

## 尚未实施

受控新生成器、桥接槽位日志、匹配容差、经过验证的target–decoy配对、H1联合决策与主检验校正、新确认实验、人类模型和文本适配。仅有本模块不能声称这些工作已完成。
