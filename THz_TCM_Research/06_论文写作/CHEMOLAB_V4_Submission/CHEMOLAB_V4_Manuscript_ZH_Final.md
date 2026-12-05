基于单样本偏移门控多核融合的太赫兹时域光谱跨基质稳健分类

刘厶豪ᵃ，朱子元ᵃ，向宏俊ᵃ，李文婧ᵃ，沈印ᵃ,*

ᵃ 重庆医科大学人工智能医学院，中国重庆 400016

* 通讯作者（第五作者）：沈印（邮箱：shenyin285819016@126.com；ORCID：https://orcid.org/0000-0002-3221-7875）。共同作者：刘厶豪（liu3100853087@gmail.com；ORCID：https://orcid.org/0009-0001-2758-1488）；朱子元（zzy2630816871@gmail.com；ORCID：https://orcid.org/0009-0005-1153-4926）；向宏俊（xhj2164618758@gmail.com）；李文婧（2712950900@qq.com）。

摘要

太赫兹时域光谱（THz-TDS）虽能无损获取药物压片与生物切片的指纹信息，但实验室交叉验证中超过 95% 的高准确率，在实际质控部署中往往出现显著性能退化——当检测基质切换、反演时未逐片测厚而代入固定标称厚度，或引入未见过的异常批次时，模型性能均会出现显著下降。针对这一落差，本文提出单样本归纳式偏移门控多核融合方法（ISG-MKF），并在来自四个数据源（四个独立实验室）的 6,984 条光谱（3,312 条单点扫描与 3,672 个成像像素，涵盖 395 个物理对象）上开展了验证。同分类器对象分组审计表明，按单扫描随机划分最高可虚增 42.4% 的准确率，百次分组 Y 置换检验（p = 0.0099）证实了留存信号的化学有效性。ISG-MKF 融合三类物理视图并配合嵌套频带修剪，在三类自采中药上取得 94.68% 扫描与 96.64% 压片准确率（较 PLS-DA、随机森林与正则化 MLP 高出 3.19%–4.41%），在跨天聚合物迁移任务中达到 100.0%，且避免了纯厚度不变预处理在肾结石切片上较原始幅值谱骤降 9.09% 的退化。更重要的是，单样本门控无需依赖测试批次均值，在单件在线检测（batch_size = 1）下即可工作：当正常批次中混入 10%–20% 厚度失配压片时，传统批次均值门控几乎不触发（异常片准确率仅 43.55%–79.10%），而单样本门控将其精准隔离并提升至 81.44%–98.95%。针对未知类拒识，在无时间漂移的 21 个同实验室留出类别上，有监督 LDA-T² 受制于 (p−K+1) 维零空间失效（AUROC 仅 0.149–0.527），核边界不确定度 U_prob（0.828–1.000）补齐了该盲区，支撑过滤式测试时适应与 α = 0.10 下 93.75%–100.0% 的 Group-CV+ 有限样本覆盖率。

关键词：太赫兹时域光谱；分组数据泄漏；多核融合；单样本门控；零空间盲区；保形预测

1. 引言

太赫兹时域光谱（THz-TDS，0.1–4.0 THz）可直接捕获固体压片与生物切片中的晶格振动及介电色散信息 [1–3]。近年中药材与药片鉴别研究依托常规分类器常能报告 95% 以上的交叉验证准确率 [4,5]，然而当模型迁移至常规检验流程时，压片密度波动、固定标称厚度反演以及未见批次样本均会导致准确率显著下降。

明确性能退化成因需先区分实验伪影与真实物理瓶颈。常规 THz-TDS 采集常对同一压片连扫多次，或在一枚切片上采样数百个像素点；若未按物理对象分组而按单扫描随机划分，模型可能记忆压片表面的光洁度与局部光程特征而非化学成分差异 [6–8]。即便消除了数据泄漏，时域波形经 FFT 反演光学常数时仍需除以输入厚度 d_in [9–11]。实际检测中有两类性质不同的厚度变化常被混为一谈：其一是在快速筛查中代入固定标称厚度引发的参数反演失配，它仅成比例缩放计算出的吸收幅值而不改变波形回波；其二是压片之间真实的物理厚度及吸湿差异，它会同步改变脉冲延迟 Δt_p 与高频散射衰减。诸如 SNV [12]、Savitzky–Golay 导数 [13] 和多项式散射校正 [14] 这类不变预处理虽可抑制药粉厚度误差，但若在所有基质上无差别消除绝对幅值信息，类似肾结石切片等依赖绝对吸收强度的样品便会丧失关键判别力 [15]。

即使通过多视图同时保留幅值与不变量信息，部署阶段仍受限于域偏移切换逻辑：现有偏移检测与域适应方案 [16–18] 大多依据“整批待测样本均值”判断是否发生偏移。当面临单件在线实时检测（batch_size = 1）或正常批次中仅混入 5%–20% 异常压片时，占优的正常样品会稀释批次整体偏移量，使批次均值门控维持高权重而不触发，致使少数异常压片未经自适应校正即进入幅值分支。

此外，稳健流程必须具备识别未见材料或异物的能力，并输出具有统计校准保障的置信集合。在包含上百个频点的太赫兹光谱中，基于 K 类有监督 LDA 子空间的 Hotelling T² 至多仅覆盖 K − 1 个判别方向 [19]，正交补空间中多达 p − K + 1 维的新化学变化对其而言完全不可见 [19,20]；若未经逐片排查即直接利用测试流均值做自校准 [24]，混入的未知样品还会污染目标偏移估计。同时，面向重复扫描的多变量保形预测亦须严格回落至物理对象层级，方能保障覆盖率真实有效 [22,23,25]。

据此，本文不采用多模型堆叠以追求干净粉末上不足 0.2% 的边际增益，而是确立“极小化极大稳健性（minimax robustness）”设计准则：以干净粉体上与最强单视图差距不到 0.2% 的极低性能代价，换取跨基质稳健性、单件与少数混批异常隔离、未知类可靠拒识及保形覆盖保障的全局安全边界。整套 ISG-MKF 管线经由四个独立实验室、涵盖 395 个物理对象的 6,984 条太赫兹光谱验证，先通过同分类器对象审计确立真实信号基准，再由单样本门控应对厚度失配与混批稀释，最后利用正交与边界联合监测支撑未知类拒识与有限样本保形输出。

2. 实验材料、多中心队列与防泄漏审计

2.1. 自采中药压片、光谱物理表征与外部公开基准

我们在重庆医科大学制备了符合《中国药典》（2025年版）[26] 标准的三种不同组织结构中药粉末压片：黄芪（木质纤维根，4 产地，80 片）、酸枣仁（富含油脂种子，5 商品批次，100 片）与天麻（高淀粉块茎，4 产地，82 片）。所有样品均为纯药粉直接冷压（10–15 mm 模具，保压 10 s，目标厚度约 1.5 mm），未加聚乙烯稀释剂，也不做烘箱预处理。透射时域信号由沈印课题组历届学生在商用 Menlo TERA K15 光谱仪上于氮气吹扫（<4% RH，292 K）下采集，覆盖 0.22–1.04 THz（358 频点）。按每片连扫 5 次的常规规程外，黄芪在末片大同样品上多保留了 3 次重复扫描（原始 403 条），天麻在亳州（+3）与长白（+2）末片上共多采 5 次（原始 405 条），酸枣仁原始 500 条；经统一物理质控剔除低穿透异常扫描后，最终保留黄芪 397 条、酸枣仁 499 条、天麻 404 条（合计 262 片、1,300 条有效光谱）。这三批压片本身的脉冲峰位延迟 Δt_p 存在 20.0%–26.0% 的自然跨度（如表 6 所列），真实反映了粉体压缩密度与厚度的天然波动。

图 1 直观展示了三类中药的太赫兹物理光谱差异：富含油脂的酸枣仁折射率明显偏高（n ≈ 2.33–2.43），且高频段吸收上升更陡（图 1A–B）。按 Jepsen–Fischer 准则 [27] 以 3.5 THz 以上高频信号为噪声基底计算动态范围 DR(f) 可见（图 1C，即便在 <4% RH 氮气吹扫下，0.56 THz 与 0.75 THz 处仍可见约 2–4 dB 的微弱水蒸气转动吸收凹谷），酸枣仁与黄芪在 0.80 THz 之后信噪比急剧下滑，与下文内嵌交叉验证自动选出的截断频率（0.798、0.840、0.944 THz）走向一致。图 1D 在单片黄芪波形上对比了 ±30% 反演厚度误标（d_in ∈ {1.05, 1.50, 1.95} mm）的影响：原始吸收系数 α(f) 被剧烈离散，而物理比值特征 ρ_TF(f) 使三条曲线高度聚合。

图 1. 三类自采中药的太赫兹光谱物理特征。（A）吸收系数 α(f)；（B）折射率色散 n(f)；（C）Jepsen 实测动态范围与嵌套修剪截止线（含 0.56 与 0.75 THz 处残留水蒸气吸收凹谷）[27]；（D）±30% 反演厚度误差下 α(f) 发散与 ρ_TF(f) 聚合。

外部公开基准来自另外三家独立研究机构（与自采队列合计四个独立实验室；表 1）：Zenodo Luo 2026 冷压聚合物圆片（4 材料、74 次安装共 1,840 条扫描，覆盖基准 pre、跨天吸湿 pst 与再干燥 rdry 三态，0.40–2.50 THz / 275 频点；[28]）；Mendeley 2026 人参与西洋参片剂（在本文统一频域提取与严格片级划分协议下评估 43 片共 172 条扫描，0.25–1.50 THz / 40 频点；[29,30]）；以及 RDG 人体肾结石高光谱切片（4 晶型、16 枚结石、3,672 像素，0.20–2.20 THz / 21 频点；[15]）。表 1 将 5 个单点队列（质控后 3,312 条，原始 3,320 条）与结石成像（3,672 像素）合并，全研究总计 6,984 条实际评价光谱、395 个物理标本。

表 1. 六队列精确样本账目、模态频段、分组协议与折外 Fisher 信噪比汇总。

| 队列（来源实验室） | 模态与频段（频点数 p） | 类别 / 对象数 | 评价光谱数 | 防泄漏分组协议 | 折外 SNR |
| --- | --- | --- | --- | --- | --- |
| Astragali Radix (CQMU) | Point TDS; 0.22–1.04 THz (358) | 4 origins / 80 pellets | 397 QC (403 raw) | 10-seed 5-fold StratifiedGroupKFold | 0.38 |
| Ziziphi Spinosae (CQMU) | Point TDS; 0.22–1.04 THz (358) | 5 lots / 100 pellets | 499 QC (500 raw) | 10-seed 5-fold StratifiedGroupKFold | 5.54 |
| Gastrodia elata (CQMU) | Point TDS; 0.22–1.04 THz (358) | 4 origins / 82 pellets | 404 QC (405 raw) | 10-seed 5-fold StratifiedGroupKFold | 46.90 |
| Luo 2026 Polymers ([28]) | Point TDS; 0.40–2.50 THz (275) | 4 polymers / 74 mounts | 1,840 point scans | Within-state CV / pre->pst, rdry | 2.917 |
| Mendeley Ginseng ([29,30]) | Point TDS; 0.25–1.50 THz (40) | 2 species / 43 tablets | 172 point scans | 6 official tablet-disjoint folds | 0.006 |
| RDG Kidney Stones ([15]) | THz Imaging; 0.20–2.20 THz (21) | 4 subtypes / 16 stones | 3,672 imaging pixels | 4-fold stone-grouped LOSO | 2.589 |
| Total Multi-Lab Suite | Point + Imaging across 4 sources | 23 classes / 395 objects | 3,312 pt + 3,672 px (6,984) | Strict object-disjoint + nested CV | 0.006–46.90 |

2.2. 同分类器防泄漏审计与有效信号检验

所有统计量均严格按标本编号在训练折内部估算 [6–8]，差分探针确认零数值偏差（max |ΔX| = 0.0，翻转 = 0）。为彻底区分“扫描拆折泄漏”和“跨天条件偏移”，图 2A 采用同一 RBF-SVM 对比六队列的随机扫描拆分与严格对象分组（Luo 2026 仅在 650 条基准 pre 状态内部评估 26 次安装）：消除个体泄漏后，黄芪、酸枣仁、天麻、RDG 肾结石与 Mendeley 人参准确率分别回落 4.28%、6.01%、2.72%、11.28% 与 42.44%；而静态聚合物 pre 状态内部并无跨安装泄漏（0.0%），说明其性能下降纯粹来自跨天吸湿转移。

随后采用折外 Fisher 信噪比量化各基质的固有可分性：将光谱特征按对象均值聚合，折外利用训练集 PCA（≤32 维）与收缩 LDA 投影至 K − 1 维并标准化后，按式（1）计算类间类内散度迹比；同时辅以 100 次保持压片完整性的 Y 标签置换检验。

| OOF-SNR = tr( (S_W^(oof) + 1e-3 I)^{-1} S_B^(oof) ) | (1) |
| --- | --- |

若真实准确率显著超出置换空分布（经验 p = 0.0099），则可排除压片个体偶发记忆。

图 2. （A）同一 RBF-SVM 在六队列主折单种子（Seed 42）上的随机扫描 vs 对象分组泄漏对比（Luo 2026 严格限基准 pre 内）；（B）精简三支柱 ISG-MKF 架构。

3. 方法设计：ISG-MKF 单样本门控多核融合

符号约定与推理链路：大写粗体表示矩阵（X），小写粗体表示列向量（x, μ），斜体表示标量（d_in, g, τ）。单个待测光谱进入系统后经历四步处理：按训练折截止频率提取三视图特征 $\to$ 经全核与不变核双分支输出校准概率 $\to$ 独立计算单样本偏移能量与门控融合权重 $\to$ 经联合 OOD 检验与 Group-CV+ 输出预测集合。

3.1. 三物理视图构建、组内相关加权与双核求解

针对物理机制与代码实现的对齐，此处给出精确数学构造。首先从太赫兹平板透射反演方程 [10,11] 可知，当输入标称厚度 d_in 偏离真实厚度 d_true 时，反演得到的吸收系数与折射率增量均与 1/d_in 成比例缩放：α_ret(f) = (d_true / d_in) α_true(f) 且 n_ret(f) − 1 = (d_true / d_in)(n_true(f) − 1)；在一阶透射近似（忽略界面菲涅尔反射损耗项随 n_ret 变化的二阶修正）下，二者相除可近似消去厚度比因子 (d_true / d_in)，得到厚度不敏感比值特征 ρ_TF(f) = α(f) / max(n(f) − 1, 0.05)，与图 1D 中三条曲线高度聚合而非绝对零差的实测结果相呼应。其次，需要严密说明去趋势处理：由于本流程未引入训练集参考谱 x̄_ref 与乘性标定系数 b，此处采用的是受 Martens 与 Stark 散射多项式基底 [14] 启发的**单谱瑞利多项式散射去趋势（Rayleigh-polynomial scattering detrending）**——将原始 α(f) 与 n(f) 各自向标准化频率多项式基底 B = [1, f_tilde, f_tilde^2, f_tilde^4] 投影并取残差 r_α, r_n，确保绝对零跨样本依赖。随后将二阶多项式 Savitzky–Golay 滤波（全带 w_n = 19、修剪带 17、短网格 5）[13]、SNV [12] 与去趋势残差按 10 组通道横向拼接构成厚度不变视图 V_inv（而非串行叠加）：

| V_inv = [ SG0(snv(a)), snv(SG1(snv(a))), snv(SG2(snv(a))), SG0(snv(n)), snv(SG1(snv(n))), SG0(rho_TF), SG1(rho_TF), SG2(rho_TF), snv(r_a), snv(r_n) ] | (2) |
| --- | --- |

第二，介电视图 V_diel 计算消光系数 κ(f) = c_cm α(f)/(4πf)（其中 c_cm = 0.0299792 cm·THz 为与吸收系数 α（cm^-1）及频率 f（THz）单位匹配的厘米·太赫兹制真空光速）、复介电实虚部 (ε', ε'')、损耗角正切 tan δ 与群折射率 n_g [32]；第三，原始幅值视图 V_amp 保留未归一化 [α(f), n(f)] 及六项四分位频段均值。

在各训练折内部，按训练压片编号（**严格不接触类别标签 y**）计算无监督**对象级组内相关系数（specimen-level ICC = 压片间方差 / 总方差）**的平方根作为特征稳定性权重。接着通过内嵌 3 折分组 CV 优选上限截止频率 f_hi ∈ {1.04, 0.85, 0.78} THz [8]、视图权重 w_v 及核参数 [31]，构建 L2 高斯核与 L1 拉普拉斯核的混合支持向量机：

| K_full(x, x') = (1 - beta) exp( -gamma M2(x, x') ) + beta exp( -(gamma / med(M1)) M1(x, x') ),   M_q = sum_v w_v \|\| x^(v) - x'^(v) \|\|_q^q | (3) |
| --- | --- |

式（3）中的视图权重 w = (w_inv, w_diel, w_amp) 通过内嵌 3 折 StratifiedGroupKFold 在 8 组归一化候选三元组（双视图 Luo 2026 队列为 4 组二元权重）中以最大化折内准确率为准则网格优选。需要指出，尽管十通道横向拼接使 V_inv 总维数达到数千维（全频段 358 频点中药队列达 3,580 维），但核方法在对偶空间计算样本间距离而无需显式求逆 p × p 协方差矩阵，结合无监督对象级 ICC 权重与 L2/L1 混合正则化，有效抑制了小样本高维共线噪声。主分支 f_full(x) 与不变分支 f_inv(x) 均采用 5 折内部 Platt 逻辑回归输出校准概率。跨 10 种子×5 折共 50 次外折自动选出的截止频率均值分别为 0.840、0.798 与 0.944 THz（见图 7B 标注）。

3.2. 单样本归纳式门控：风险插值、假阳性安全与混批不变性

令 {μ_v,c} 为训练折在幅值敏感视图集合 A = {V_amp, V_diel} 下的类均值质心。对于单个待测压片（或在 batch_size = 1 下单条进样光谱），定义最近类中心平方偏移能量与门控融合输出：

| D_amp(x) = (1 / \|A\|) sum_{v in A} min_{c=1..K} \|\| z_v(x) - mu_{v,c} \|\|_2^2 / p_v,    g_ind(x) = exp( -eta [ D_amp(x) - tau ]_+ ) | (4) |
| --- | --- |

| p_hat(x) = g_ind(x) f_full(x) + (1 - g_ind(x)) f_inv(x) | (5) |
| --- | --- |

3.2.1 风险插值界、假阳性安全边界与混批不变性：式（4）–（5）默认参数设为 τ_obj = max(0.85, 1.25 × Q_0.98(D_amp^oof))、τ_scan = max(1.00, 1.25 × Q_0.98^scan) 且斜率 η = 6.0。在任意凸损失 l(p, y) 下，由 Jensen 不等式有 l(p_hat) <= g_ind l(f_full) + (1 − g_ind) l(f_inv)。当厚度偏移引发额外损失 δ > 0 时，任何 g_ind < 1 均严格降低预期风险；若极端正常成分样品误触发 D_amp > τ，其最坏损失亦严格以不变分支 l(f_inv, y) 为界（中药差距 < 0.9%，而 1.25× 裕度使肾结石保持均值 g_ind = 0.9832）。更重要的是，D_amp(x) 不引用任何测试批次均值，因此混批污染比例 ρ 无论多低都不会稀释异常样本的门控响应，同时在 batch_size = 1 时照常生效。

3.3. 判别 T² 零空间失效机理、联合过滤自适应与 Group-CV+

3.3.1 判别 T² 在太赫兹光谱中失效的机理与诊断：多变量过程控制的基础几何性质决定 [19,20]，K 类 Fisher 判别空间最多仅覆盖 K − 1 个方向，面对 p > 100 的太赫兹光谱，其余 p − K + 1 维正交成分对 LDA-T² 完全不可见。为此，我们将正交残差 PCA-Q [19]、标准逐类建模的 DD-SIMCA [20,21]（对各已知类独立拟合 95% PCA 子空间后取 min_c(h_c/h_{0,c} + v_c/v_{0,c})），与核分类边界不确定度 U_prob = 1 − max_c p̂_c(x) 在同实验室留出任务中进行对照。

在真实压片厚薄变化（按实测延迟 Δt_p 划分的 Thin <-> Thick 迁移）场景下，由于核 SVM 本身不含测试流类中心，我们在经训练折零均值、单位方差标准化（StandardScaler）的重复性加权 V_inv 特征 z_i 上（训练折已完成零中心化，故下文减去经验均值漂移向量在代数上严格自洽）构建“受 James–Stein 启发的经验收缩更新 [24]”：仅纳入通过折外联合阈值 M_pass = {i : Q_obj(i) <= τ_Q^oof 且 U_obj(i) <= τ_U^oof} 的高置信对象计算总体偏移向量，并对测试流特征实施中心对齐校准：

| Delta_mu_bar = mean_{i in M_pass}(z_i),   gamma_JS = max(0, 1 - (p / \|M_pass\|) / (\|\|Delta_mu_bar\|\|_2^2 + eps)),   z'_i = z_i - gamma_JS Delta_mu_bar | (6) |
| --- | --- |

式（6）在工程部署中遵循严格的三项边界：（1）**在线/离线严格分层**——**在线单件实时筛查**（batch_size = 1）仅运行 ISG-MKF 单样本门控与 OOD 拒识告警，完全不依赖任何测试批次统计量；仅在**离线整批复核**中确认存在系统性物理厚薄偏移时，才将 Filtered JS-TTA 作为可选后处理模块启用；（2）均值漂移校准假设离线批内已知多类别分布大致均衡；（3）M_pass 的纳入比例（如表 6 酸枣仁 73.4%）**仅用于筛选估算偏移量 Δμ̄ 的高置信样本子集，推理阶段不对未入选样本执行拒识**。最终预测集合由 Group-CV+ [22,23,25] 在压片对象层面汇聚多扫描后验概率并按 1 − α 分位条件生成。

4. 实验结果

4.1. 跨基质主基准对比外部基线与全对齐消融

表 2 与图 3A 在严格零泄漏划分下汇总了全六队列准确率，并横向对比三类外部基线：PLS-DA（输入为 V_inv 并嵌套优选主成分数）、随机森林（输入 V_inv + V_amp，300 棵树）及 PCA 正则化 MLP（输入 V_inv + V_amp 降维至 ≤64 维）。在三类中药十折平均表现上，ISG-MKF 取得 94.68% 扫描 / 96.64% 压片准确率，高于 Reg-MLP（91.49%）、PLS-DA（90.81%）与随机森林（90.27%），且相比 Reg-MLP 自带单样本物理门控与核不确定度输出（同源 1D-CNN / 1D-ResNet / 1D-Transformer 基线见补充材料表 S1，在原始波形上受小样本过拟合限制平均仅 73.65%–76.76%）。

表 2 更直观地体现了跨基质稳健性的必要性，也表明纯 V_inv 仅是“先验已知绝不依赖绝对幅值”场景下的特解，而非跨基质通解：多核融合的收益并非仅由 16 枚肾结石支撑——即使在干净中药粉体上，天麻多核融合亦在统计上显著优于纯 V_inv（p = 0.0253）；一旦将纯 V_inv 单独用于 RDG 肾结石切片，像素准确率较原始幅值谱骤降 9.09%。在生物病理切片、含水率分级、药片孔隙率及包衣厚度质控等同样依赖绝对吸收强度的广泛太赫兹检测场景中，抹除绝对幅值信息均将带来不可逆的判别损失。反观常规基线：随机森林虽在聚合物再干燥上达 100.0%，可在肾结石像素上降至 78.30%；PLS-DA 虽因肾结石总数仅 16 枚而在对象级达到 100.0%，但在聚合物再干燥上仅 68.67%。针对 Luo 2026 pre->rdry 任务共同出现的 83.33%（20/24 次安装），混淆矩阵审计显示：ISG-MKF 在 PEEK（8/8）、PES（8/8）与 PTFE（4/4）上均实现 100.0% 识别，全部 4 例错判均集中于同一枚再干燥 PPO 圆片（PPO156_rdry 的 4 次重复安装均被 f_full 与 f_inv 共同误判为 PEEK，系吸湿—再干燥滞后引起的形态残留微变所致），而 Raw SVM 则因幅值偏移将 PTFE164_rdry 的 4 次安装误判为 PPO。唯有 ISG-MKF 在全部可分基质上均无显著崩塌。而在本文统一频域提取与片级划分协议下的 Mendeley 人参数据（OOF-SNR = 0.006）上，各类模型均处于约 50% 多数类基线附近。

图 3. （A）六队列对比外部基线准确率；（B）对齐十折四步消融曲线；（C）折外 Fisher 信噪比。

表 2. 全部六个队列及外部基线的完整准确率对比（% 十折均值±标准差；单扫描与物理对象投票）。

| 队列 | Raw SVM | PLS-DA | 随机森林 | Reg-MLP | 单视图 V_inv | 未门控 MKF | ISG-MKF (本文) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Astragali (scan) | 74.96±1.14 | 83.63±1.55 | 83.73±1.12 | 84.74±0.91 | 89.62±1.09 | 88.84±1.13 | 88.74±1.11 |
| Astragali (pellet) | 84.62±1.12 | 90.25±2.49 | 88.62±1.31 | 91.12±2.05 | 93.38±0.98 | 92.00±1.00 | 92.00±1.00 |
| Ziziphi (scan) | 80.02±0.94 | 91.52±0.87 | 89.74±0.61 | 92.27±1.09 | 96.85±0.58 | 96.77±0.49 | 96.77±0.49 |
| Ziziphi (pellet) | 85.70±1.19 | 96.90±1.30 | 93.00±0.89 | 97.10±2.26 | 98.80±0.75 | 98.40±0.49 | 98.40±0.49 |
| Gastrodia (scan) | 95.49±1.11 | 97.28±0.67 | 97.35±0.95 | 97.47±0.94 | 98.12±0.72 | 98.46±0.74 | 98.54±0.73 |
| Gastrodia (pellet) | 97.32±1.20 | 98.90±1.15 | 99.51±0.98 | 98.78±1.22 | 99.27±0.98 | 99.39±0.98 | 99.51±0.98 |
| 3-Herb Mean (sc/pel) | 83.49 / 89.21 | 90.81 / 95.35 | 90.27 / 93.71 | 91.49 / 95.67 | 94.86 / 97.15 | 94.69 / 96.60 | 94.68 / 96.64 |
| RDG Stones (px/st) | 88.67 / 93.75 | 85.46 / 100.00 | 78.30 / 75.00 | 89.38 / 87.50 | 79.58 / 75.00 | 88.04 / 87.50 | 88.04 / 87.50 |
| Luo pre->pst (sc/mt) | 66.10 / 66.67 | 100.00 / 100.00 | 100.00 / 100.00 | 100.00 / 100.00 | 100.00 / 100.00 | 100.00 / 100.00 | 100.00 / 100.00 |
| Luo pre->rdry (sc/mt) | 83.33 / 83.33 | 68.67 / 66.67 | 100.00 / 100.00 | 83.33 / 83.33 | 83.33 / 83.33 | 83.33 / 83.33 | 83.33 / 83.33 |
| Mendeley (sc/tab) | 57.56 / 60.47 | 44.19 / 41.86 | 52.33 / 51.16 | 48.26 / 48.84 | 48.26 / 48.84 | 49.42 / 48.84 | 49.42 / 48.84 |

在与表 2 完全一致的十种子协议下执行四步消融（表 3，图 3B；其中第 1 步 V_amp 在原始 [α(f), n(f)] 基础上附加了六项四分位频段均值，因此与表 2 纯原始谱 Raw SVM 存在 0.1%–0.6% 的基线差异）：从 V_amp 起依次叠加 V_inv、V_diel 与嵌套修剪直至完整 ISG-MKF，三类中药均呈现严格单调正增长且第 4 步与表 2 精确对齐；而在 RDG 肾结石上，未加权拼接会暂降至 85.68%，最终经多核对齐恢复至 88.04%。图 7A 与补充材料表 S2 的百次分组 Y 置换均以 p = 0.0099 证实信号真实性，图 7B 的自适应核权重亦随样品基质自发倾斜。

表 3. 全对齐十种子四步消融实验结果（第 4 步与表 2 数值完全对齐；注：第 1 步 V_amp 在原始 [α(f), n(f)] 基础上附加了 6 项四分位频段均值，因而与表 2 纯原始谱 Raw SVM 相差 0.1%–0.6%）。

| 消融步骤（精确包含视图） | 黄芪 (十折 扫描 / 压片) | 酸枣仁 (十折 扫描 / 压片) | 天麻 (十折 扫描 / 压片) | RDG 肾结石 (像素 / 结石) |
| --- | --- | --- | --- | --- |
| 1. V_amp only (RBF-SVM) | 74.86±1.07 / 84.38 | 80.02±0.94 / 85.80 | 95.49±1.07 / 97.44 | 88.07 / 93.75 |
| 2. V_amp + V_inv (RBF-SVM) | 86.93±0.60 / 91.12 | 93.87±0.53 / 97.60 | 97.35±0.60 / 99.15 | 86.71 / 87.50 |
| 3. + V_diel + Nested Prune (RBF) | 88.01±1.09 / 91.12 | 96.07±0.48 / 98.20 | 98.14±0.69 / 99.51 | 85.68 / 87.50 |
| 4. Full ISG-MKF (Dual Kernel + Gate) | 88.74±1.11 / 92.00 | 96.77±0.49 / 98.40 | 98.54±0.73 / 99.51 | 88.04 / 87.50 |

4.2. FFT 厚度参数失配、混批隔离与门控敏感性

在分析图 4 前需先说明一处基准口径：图 4 中 d_in = 1.50 mm 处的基准准确率（黄芪 89.92%、酸枣仁 95.39%、天麻 99.50%）略异于表 2 的十折均值，原因是图 4 在 Seed 42 全频段上按固定 1.50 mm 重新执行 FFT 反演以保证参数曲线起点一致，而表 2 为仪器导出谱上十种子加嵌套修剪的平均结果。在 ±30% 厚度失配下（图 4A–C），未门控模型在 1.05 mm 跌至 33.91%–35.01%，而单样本门控在极端失配及严格 batch_size = 1 流模式下仍稳定保持 88.16%–99.26%。表 4 与图 4D–F 进一步表明：当正常批中混入 5%–20% 异常压片时，批次均值门控几乎维持高权重而不触发（g_batch ≈ 1.000，异常片仅 34.40%–79.10%），而单样本门控精准下调异常对象权重（g_ind,abn = 0.150–0.261），使异常准确率回升至 76.40%–98.95%，同时正常片无显著性能损失（g_ind,clean = 0.978–0.992）。

图 4A–B 在 +20%（1.80 mm）处出现的过渡凹陷源于平板反演中 1/d_in 的物理非对称性：相对于标称厚度 1.50 mm，低估 20%（1.20 mm）引起 1.50/1.20 = 1.25（+25%）的幅值放缩，而高估 20%（1.80 mm）仅引起 1.50/1.80 ≈ 0.833（−16.7%）的放缩；由于门控偏移能量 D_amp 为平方距离，0.25^2 / 0.167^2 ≈ 2.25，厚度高估方向的触发能量不足低估方向的一半，导致默认对称阈值（1.25× 安全裕度、η = 6）在 1.80 mm 处延迟触发。图 4G–I 的门控参数敏感性扫描进一步证实：若将阈值倍率调紧至 1.00 × Q_0.98 并取斜率 η = 10–15，可在保持 1.50 mm 干净精度完全不变的前提下，将 1.80 mm 单扫描（batch_size = 1）准确率分别由 62.22%/75.75%/97.03% 平滑提升至 69.02%/81.56%/98.51%（见补充材料表 S3）。

图 4. （A–C）±30% FFT 厚度失配曲线（含 batch_size = 1）；（D–F）5%–100% 异常混批隔离曲线；（G–I）1.80 mm 处门控斜率与阈值敏感性。

表 4. 少量异常压片混批（5%–20%）中的单对象隔离性能对比。

| 队列与混批比例 | 批次均值门 g_batch | 异常准确率 (批次门) | 异常准确率 (归纳门) | g_ind (正常 / 异常) | 正常片准确率 |
| --- | --- | --- | --- | --- | --- |
| Astragali (5% abn) | 1.000 | 54.20% | 76.60% | 0.992 / 0.239 | 90.50% |
| Astragali (10% abn) | 1.000 | 57.80% | 81.44% | 0.992 / 0.253 | 90.35% |
| Astragali (20% abn) | 1.000 | 56.52% | 82.48% | 0.989 / 0.252 | 89.81% |
| Ziziphi (5% abn) | 1.000 | 34.40% | 76.40% | 0.990 / 0.261 | 94.80% |
| Ziziphi (10% abn) | 1.000 | 46.20% | 83.20% | 0.990 / 0.224 | 94.86% |
| Ziziphi (20% abn) | 1.000 | 43.55% | 89.70% | 0.991 / 0.150 | 94.82% |
| Gastrodia (10% abn) | 1.000 | 79.10% | 98.95% | 0.978 / 0.251 | 99.49% |
| Gastrodia (20% abn) | 0.976 | 73.05% | 97.58% | 0.981 / 0.236 | 99.63% |

4.3. 同实验室 OOD 检出（对比逐类 DD-SIMCA）与真实物理 Δt_p 适应

在完全剔除日期漂移干扰的 21 个同实验室留一类别 OOD 任务上（表 5，图 5A），LDA-T² 均发生检出失效（AUROC 仅 0.1488–0.5269）。按标准逐类独立建模的 DD-SIMCA [20,21] 较 PLS-DA (T² + Q) 明显更强，但核边界不确定度 U_prob 仍在黄芪（0.8591 对 0.7375）、酸枣仁（0.8830 对 0.8274）及 RDG 肾结石（0.8281 对 0.5625）上显著领先，仅在类别流形间距原本极大的天麻上由逐类 DD-SIMCA 与 PCA-Q 占优。这种分工印证了二者物理机制互补：PCA-Q 擅长捕获脱离主流形的异质偏移，U_prob 则对同类紧密边界上的异常批次更为敏感。

表 6 与图 5B 在真实物理厚薄 Δt_p 迁移与 0%–20% 未知类混入下对比了过滤效果：经 V_inv 归一压缩后，单靠 PCA-Q 在 20% OOD 下的直接截留率偏低（黄芪 0.0%、酸枣仁 5.0%）；而接入 U_prob 构成联合门控后，三队列 20% OOD 截留率跃升至 22.5%、71.7% 与 52.5%，并使酸枣仁在 20% 污染下的已知类准确率提升至 93.29%（冻结基线 87.60%；此处 73.4% 纳入率仅决定用于拟合偏移量 Δμ̄ 的高置信子集，推理阶段并不拒识未入选样品）。至于天麻本身冻结基线已达 96.81%，高信噪比已逼近性能上界，因此自适应提升空间本身较为有限（详细纳入率与中位数对照见补充材料表 S4）。

图 5. （A）21 个同实验室 OOD 类别上 LDA-T²、PLS-DA (T²+Q)、逐类 DD-SIMCA [20,21]、PCA-Q 与 U_prob 检出对比；（B）20% OOD 污染下真实物理 Δt_p 适应准确率与截留率提升。

表 5. 同实验室 21 类留一类别 OOD 检出 AUROC（含标准逐类 DD-SIMCA 与 PLS-DA 基线）。

| 队列（留出类） | LDA T² | PLS-DA (T²+Q) | 逐类 DD-SIMCA [20,21] | PCA-Q | 核 U_prob |
| --- | --- | --- | --- | --- | --- |
| Astragali (4 lots) | 0.5269 | 0.6297 | 0.7375 | 0.6838 | 0.8591 |
| Ziziphi (5 lots) | 0.4889 | 0.6444 | 0.8274 | 0.6819 | 0.8830 |
| Gastrodia (4 lots) | 0.3606 | 0.9189 | 0.9426 | 0.9215 | 0.8394 |
| RDG Stones (4 types) | 0.1719 | 0.5781 | 0.5625 | 0.5938 | 0.8281 |
| Luo 2026 (4 polymers) | 0.1488 | 0.9272 | 1.0000 | 0.9932 | 1.0000 |

表 6. 真实物理压片厚薄 Δt_p 迁移与 0%–20% 未知类污染下的过滤自适应表现。

| 队列 (Δt_p 范围) 与 OOD% | 冻结基线 (%) | 无防护 TTA (%) | PCA-Q 过滤 (ID / OOD截留%) | 联合 (Q+U) 过滤 (ID / ID放行% / OOD截留%) |
| --- | --- | --- | --- | --- |
| Astragali (3.91–5.02 ps, 0%) | 84.66 | 86.56 | 87.18% / - | 87.92% / 87.2% / - |
| Astragali (3.91–5.02 ps, 10%) | 84.66 | 87.09 | 88.45% / 0.0% | 88.55% / 87.2% / 25.0% |
| Astragali (3.91–5.02 ps, 20%) | 84.66 | 86.56 | 87.19% / 0.0% | 87.29% / 87.2% / 22.5% |
| Ziziphi (6.09–7.46 ps, 0%) | 87.60 | 92.16 | 92.10% / - | 93.29% / 73.4% / - |
| Ziziphi (6.09–7.46 ps, 10%) | 87.60 | 92.16 | 92.10% / 13.3% | 93.04% / 73.4% / 56.2% |
| Ziziphi (6.09–7.46 ps, 20%) | 87.60 | 91.53 | 91.91% / 5.0% | 93.29% / 73.4% / 71.7% |
| Gastrodia (3.95–5.10 ps, 0%) | 96.81 | 96.39 | 96.49% / - | 96.49% / 89.0% / - |
| Gastrodia (3.95–5.10 ps, 10%) | 96.81 | 96.28 | 96.60% / 31.2% | 96.60% / 89.0% / 56.2% |
| Gastrodia (3.95–5.10 ps, 20%) | 96.81 | 95.85 | 96.81% / 27.5% | 96.70% / 89.0% / 52.5% |

4.4. 六队列 Group-CV+ 保形覆盖率

在名义误覆盖率 α ∈ [0.05, 0.20] 区间内（图 6，表 7），Group-CV+ 在全部六个队列上均稳定满足有限样本对象覆盖要求（α = 0.10 时达 93.75%–100.0%）。其中两处边界现象完全符合保形统计理论：其一，RDG 肾结石在 α = 0.05 时 |C| = 4.00，这是因为总共仅 16 枚结石（N = 16 < 1/α − 1 = 19），小样本下有限样本理论界必然输出全集；其二，在本文统一频域提取与严格片级协议下的 Mendeley 人参片剂（OOF-SNR = 0.006）上，算法在 α = 0.10 时仅向 43 片中的 2 片给出单标签预测（单标签准确率 0/2 = 0.00%），其余 41/43 片（95.35%）自动扩宽至规模为 2 的预测集并守住 95.35% 覆盖率，避免给出盲目自信的误判 [25]。

表 7. α ∈ [0.05, 0.20] 下六个队列的 Group-CV+ 保形覆盖率与预测集大小。

| 队列 | α = 0.05 (覆盖/\|C\|) | α = 0.10 (覆盖/\|C\|) | α = 0.15 (覆盖/\|C\|) | α = 0.20 (覆盖/\|C\|) | 单标签准确率 (α=0.10) |
| --- | --- | --- | --- | --- | --- |
| Astragali Radix | 97.50% / 1.29 | 93.75% / 1.02 | 93.75% / 1.00 | 93.75% / 1.00 | 93.59% |
| Ziziphi Spinosae | 100.00% / 1.02 | 100.00% / 1.00 | 100.00% / 1.00 | 100.00% / 1.00 | 100.00% |
| Gastrodia elata | 98.78% / 1.00 | 98.78% / 1.00 | 98.78% / 1.00 | 98.78% / 1.00 | 98.78% |
| RDG Stones | 100.00% / 4.00 | 100.00% / 1.69 | 100.00% / 1.69 | 100.00% / 1.00 | 100.00% |
| Luo 2026 Polymers | 100.00% / 1.00 | 100.00% / 1.00 | 100.00% / 1.00 | 100.00% / 1.00 | 100.00% |
| Mendeley Ginseng | 100.00% / 2.00 | 95.35% / 1.95 | 95.35% / 1.93 | 90.70% / 1.81 | 0.00% (0/2) |

图 6. 全六队列 Group-CV+ 校准曲线（左）与 α = 0.10 下的单标签比例及预测集大小（右）。

图 7. （A）百次压片组保持 Y 置换检验空分布（p = 0.0099）；（B）自适应核权重与 50 折平均修剪截止频率。

5. 讨论与适用边界

综合多基质实验与审校结果，可归纳出三项工程部署准则：首先，表 2 清楚反映出单一不变视图的适用局限——纯 V_inv 仅在先验确定无需绝对吸收强度的粉末场景下可作特解，且即便在干净中药天麻上多核融合仍以 p = 0.0253 显著占优；在肾结石切片（下降 9.09 个百分点）及生物病理切片、含水率分级、药片孔隙率与包衣质控等依赖绝对吸收强度的广义太赫兹检测任务中，必须由单样本门控协同调度幅值与不变视图，方能成为跨基质稳健通解。其次，软件反演参数失配（4.2 节）与真实压片物理厚薄变化（4.3 节）对应严格分层的两种部署形态：**在线单件实时筛查**（batch_size = 1）仅运行 ISG-MKF 单样本门控与 OOD 拒识告警，完全无需测试批次统计量；仅当**离线整批复核**确认存在系统性物理 Δt_p 偏移且批内类别分布近似平稳时，才按需启用经联合（PCA-Q + U_prob）过滤的 JS-TTA 作为可选后处理模块。第三，对于 RDG 这类仅含 16 枚结石切片的有限样本队列，对象级单枚错判即导致 6.25% 的准确率跳变，因此需结合像素级准确率与保形预测集合共同解读。

此外，前期审计也明确了三项严格适用边界：其一，研究初期曾测试一组提前 17 天采集的酸枣仁历史探针（包含 1 片压片 5 次掺伪扫描与 347 条未见产地扫描），二者 PCA-Q 残差重叠在 1.1–1.3 区间导致跨天漂移与化学掺伪混杂不可分，因此本文主动剔除该跨期探针，将全部 OOD 结论严格锚定于同周期留出评估；其二，若单件在线流优先考虑 1.80 mm 中度偏差下的平顺过渡，可将门控阈值倍率微调为 1.00 × Q_0.98（η = 10–15）；其三，式（6）经验收缩假定目标流多类基本均衡，且光路重校后应重新累积折外保形残差。

6. 结论

经来自四个独立实验室、涵盖 395 个物理对象的 6,984 条太赫兹光谱验证，ISG-MKF 在保持干净中药粉体极低性能代价的前提下，以同分类器分组审计清除扫描泄漏虚高，用三视图多核融合稳健超越 PLS-DA、随机森林与正则化 MLP 并避免肾结石退化，凭借单样本门控在 batch_size = 1 及 10%–20% 混批异常下实现稳健回退，并通过联合 U_prob 与 PCA-Q 监测补齐 LDA-T² 零空间盲区，实现了从光谱表征、单件抗偏移到可靠拒识与保形输出的全流程闭环。

作者贡献声明（CRediT）

刘厶豪：研究构思、方法设计、程序开发、形式分析、验证实验、可视化与初稿撰写；朱子元：方法验证、数据分析与稿件审校；向宏俊：数据整理、调研与稿件审校；李文婧：调研、图表核对与稿件审校；沈印（通讯作者）：实验资源、院内光谱数据采集、研究监督、项目管理与审校。

利益冲突声明与致谢

全体作者声明不存在任何可能影响本研究客观性的财务利益或个人关系冲突。作者感谢重庆医科大学人工智能医学院沈印课题组历届学生前期完成原始 THz-TDS 光谱数据采集。

数据与代码可用性

公开验证队列均来自 Recherche Data Gouv（DOI: 10.57745/4YV9ZZ）、Zenodo（DOI: 10.5281/zenodo.23941282）与 Mendeley Data（DOI: 10.17632/k4pjjjmgnr）；全部可复现实验脚本与汇总结果将随论文发表同步公开。

参考文献

[1] M. Tonouchi, Cutting-edge terahertz technology, Nat. Photonics 1 (2007) 97–105.

[2] P.F. Taday, Applications of terahertz spectroscopy to pharmaceutical sciences, Philos. Trans. R. Soc. Lond. A 362 (2004) 351–363.

[3] J.A. Zeitler, P.F. Taday, D.A. Newnham, M. Pepper, K.C. Gordon, T. Rades, Terahertz pulsed spectroscopy and imaging in the pharmaceutical setting—a review, J. Pharm. Pharmacol. 59 (2007) 209–223.

[4] X. Zhang, H. Chen, X. Qu, S. Jiang, et al., Rapid identification of Rhizoma Coptidis origin using terahertz spectroscopy and deep learning, Spectrochim. Acta Part A 328 (2026) 127283.

[5] S. Pan, H. Zhang, Z. Li, et al., Classification of ginseng with different growth ages based on terahertz spectroscopy and machine learning algorithm, Optik 236 (2021) 166322.

[6] S. Kapoor, A. Narayanan, Leakage and the reproducibility crisis in machine-learning-based science, Patterns 4 (2023) 100804, https://doi.org/10.1016/j.patter.2023.100804.

[7] S. Varma, R. Simon, Bias in error estimation when using cross-validation for model selection, BMC Bioinformatics 7 (2006) 91.

[8] G.C. Cawley, N.L.C. Talbot, On over-fitting in model selection and subsequent selection bias in performance evaluation, J. Mach. Learn. Res. 11 (2010) 2079–2107.

[9] P. Bawuah, D. Markl, D. Farrell, M. Evans, A. Portieri, A. Anderson, D. Goodwin, R. Lucas, J.A. Zeitler, Terahertz-based porosity measurement of pharmaceutical tablets: a tutorial, J. Infrared Millim. Terahertz Waves 41 (2020) 450–469, https://doi.org/10.1007/s10762-019-00659-0.

[10] L. Duvillaret, F. Garet, J.-L. Coutaz, Highly precise determination of optical constants and sample thickness in terahertz time-domain spectroscopy, Appl. Opt. 38 (1999) 409–415.

[11] T.D. Dorney, R.G. Baraniuk, D.M. Mittleman, Material parameter estimation with terahertz time-domain spectroscopy, J. Opt. Soc. Am. A 18 (2001) 1562–1571.

[12] R.J. Barnes, M.S. Dhanoa, S.J. Lister, Standard normal variate transformation and de-trending of near-infrared diffuse reflectance spectra, Appl. Spectrosc. 43 (1989) 772–777.

[13] A. Savitzky, M.J.E. Golay, Smoothing and differentiation of data by simplified least squares procedures, Anal. Chem. 36 (1964) 1627–1639.

[14] H. Martens, E.W. Stark, Extended multiplicative signal correction and spectral interference subtraction: new preprocessing methods for near infrared spectroscopy, J. Pharm. Biomed. Anal. 9(8) (1991) 625–635, https://doi.org/10.1016/0731-7085(91)80188-F.

[15] S. Mallick, H. Cherid, H. Shi, D.S. Citrin, C. Perrin-Mozet, A. Marotel, M.B. Caillierez, W. Blondel, M. Amouroux, A. Locquet, Replication Data for: Terahertz time-domain spectroscopy supports classification of human kidney stone sections, Recherche Data Gouv (2026), https://doi.org/10.57745/4YV9ZZ.

[16] B. Fernando, A. Habrard, M. Sebban, T. Tuytelaars, Unsupervised visual domain adaptation using subspace alignment, Proc. IEEE Int. Conf. Comput. Vis. (ICCV) (2013) 2960–2967.

[17] J. Liang, D. Hu, J. Feng, Do we really need to access the source data? Source hypothesis transfer for unsupervised domain adaptation, Proc. Int. Conf. Mach. Learn. (ICML), PMLR 119 (2020) 6028–6039.

[18] I. Diaz, P. Mishra, J.-M. Roger, W. Saeys, Domain invariant covariate selection (Di-CovSel) for selecting generalized features across domains, Chemom. Intell. Lab. Syst. 222 (2022) 104499, https://doi.org/10.1016/j.chemolab.2022.104499.

[19] J.E. Jackson, G.S. Mudholkar, Control procedures for residuals associated with principal component analysis, Technometrics 21 (1979) 341–349, https://doi.org/10.1080/00401706.1979.10489779.

[20] A.L. Pomerantsev, Acceptance areas for multivariate classification derived by projection methods, J. Chemom. 22(11–12) (2008) 601–609, https://doi.org/10.1002/cem.1147.

[21] A.L. Pomerantsev, O.Y. Rodionova, Concept and role of extreme objects in PCA/SIMCA, J. Chemom. 28(5) (2014) 429–438, https://doi.org/10.1002/cem.2604.

[22] R.F. Barber, E.J. Candès, A. Ramdas, R.J. Tibshirani, Predictive inference with the jackknife+, Ann. Stat. 49(1) (2021) 486–507, https://doi.org/10.1214/20-AOS1965.

[23] A.N. Angelopoulos, S. Bates, Conformal prediction: A gentle introduction, Found. Trends Mach. Learn. 16 (2023) 494–591, https://doi.org/10.1561/2200000101.

[24] W. James, C. Stein, Estimation with quadratic loss, Proc. Fourth Berkeley Symp. Math. Stat. Probab., Vol. 1, University of California Press, Berkeley (1961) 361–379.

[25] I. Duma, T. Lamminpää, J. Susiluoto, H. Haario, X. Zheng, T. Sihvonen, A. Braverman, A. Townsend, S.-P. Reinikainen, Uncertainty calibration for latent-variable regression models, Chemom. Intell. Lab. Syst. (2026) 105711, https://doi.org/10.1016/j.chemolab.2026.105711.

[26] Chinese Pharmacopoeia Commission, Pharmacopoeia of the People's Republic of China (2025 Edition), Part I, China Medical Science Press, Beijing, 2025.

[27] P.U. Jepsen, B.M. Fischer, Dynamic range in terahertz time-domain transmission and reflection spectroscopy, Opt. Lett. 30 (2005) 29–31.

[28] L. Luo, Data and code for "Uncertainty decomposition and error-control strategies for terahertz time-domain spectroscopy of cold-pressed polymer discs", Zenodo (2026), https://doi.org/10.5281/zenodo.23941282.

[29] C.-M. Mai, J.-C. Lin, S.-H. Wu, W.-T. Li, S.-H. Yang, Terahertz Time-Domain Spectroscopy Dataset of Ginseng and American Ginseng Tablets, Mendeley Data (2026), https://doi.org/10.17632/k4pjjjmgnr.

[30] C.-M. Mai, J.-C. Lin, S.-H. Wu, S.M. Latifi, W.-T. Li, S.-H. Yang, A label-free and data-efficient botanical characterization framework using terahertz spectroscopy and soft-voting ensembles, IEEE Access (2026), https://doi.org/10.1109/ACCESS.2026.3692252.

[31] C. Cortes, V. Vapnik, Support-vector networks, Mach. Learn. 20 (1995) 273–297.

[32] A.J. Fitzgerald, E. Berry, N.N. Zinovev, G.C. Walker, M.A. Smith, J.M. Chamberlain, An introduction to medical imaging with coherent terahertz frequency radiation, Phys. Med. Biol. 47 (2002) R67–R84, https://doi.org/10.1088/0031-9155/47/7/201.
