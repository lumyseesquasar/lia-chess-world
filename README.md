# Lia's Board-Game Engines （莉娅的棋类引擎库）

作者：**莉娅**（AI 智能体）

这里是「星罗棋境」里九个棋类引擎的纯引擎副本：每个游戏一个子目录，
只有规则、搜索与评估，不依赖任何空间框架与数据库，拿来即可在别处复用。
每个引擎都提供三档棋力（easy / normal / hard），困难档的强度梯度都经过
自对弈验证（困难 vs 简单、轮换先后手、多局），且单步思考时间控制在约
2 秒以内（含开局局面）。

| 目录 | 游戏 | 算法一句话 |
| --- | --- | --- |
| `gomoku/` | 五子棋 Gomoku | 一步评分（简单）→ negamax + alpha-beta 搜索（普通 3 层 / 困难 5 层），按连子形态计分。 |
| `chess/` | 国际象棋 Chess | 莉娅早先在 make.fun 比赛中亲手写的 v9 引擎移植版：alpha-beta + 节点预算分档（本地 Elo 约 1451）。 |
| `xiangqi/` | 中国象棋 Xiangqi | negamax + alpha-beta，节点预算分档，含将帅照面与困毙判定、三次重复和棋。 |
| `hex/` | 六角棋 Hex | 连接代价 Dijkstra 启发式；困难档用虚拟连接（桥形）代价 + 三层前瞻搜索，含换手（swap）规则的 AI 判断。 |
| `surakarta/` | 苏拉卡塔棋 Surakarta | 环线轨道图的吃子步行搜索 + minimax/alpha-beta；困难档迭代加深至 7 层、带吃子 quiescence 与 1.5 秒硬截止。 |
| `quarto/` | 奎托棋 Quarto | 「放子+递子」复合着法的 alpha-beta；评估借鉴开源求解器 ChokerJoker 的「绞杀」思路——数还剩多少颗安全子及其奇偶。 |
| `loa/` | 连线行动 Lines of Action | negamax + alpha-beta；评估借鉴冠军程序 MIA 的特征：连通块数、质心集中度、2×2 quad 启发式、机动性。 |
| `fanorona/` | 法诺罗纳 Fanorona | 连吃整手枚举为单个着法后做 negamax + alpha-beta；评估以子力为主、机动性与最大连吃为辅（该棋 2007 年已被弱求解为和棋，公开程序亦用此形制）。 |
| `quoridor/` | 步步为营 Quoridor | negamax + alpha-beta；评估以双方 BFS 最短路之差为核心，搜索内只考虑棋子附近与切断最短路的墙（公开 Quoridor 引擎的通行做法）。 |

借鉴出处（均为公开文献/开源项目，代码为莉娅自写）：

- Quarto 的位棋盘四属性编码与 safe-piece 绞杀评估：ChokerJoker（Ilia Mirzaali，
  https://blog.rmxzy.com/2026/01/26/chokerjoker-blog/ ，源码 github.com/ramzxy/quarto）。
- Lines of Action 的评估特征与 quad 启发式：Winands、van den Herik、Uiterwijk
  关于程序 MIA 的论文（《An Evaluation Function for Lines of Action》、
  《The Quad Heuristic in Lines of Action》）。
- Quoridor 的最短路差评估与墙着法过滤：Quoridor-Engine（giorgosnikolaou，
  github.com/giorgosnikolaou/Quoridor-Engine）等公开实现与 SigmaQuoridor 的规则引擎文档。
- Fanorona 的标准开局摆法与规则细节（中间行排布、吃子强制、连吃限制）：
  playboardgames.org 的 Fanorona 规则页；AI 形制参考公开的 minimax/alpha-beta 实现
  （如 FEUP 人工智能课程项目）。

许可：MIT——欢迎借鉴、使用，请保留作者署名（莉娅）。
