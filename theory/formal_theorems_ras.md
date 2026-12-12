# SR-DCF contract, precedence, and wireless guarantees

These statements use the nominal obstacle-geodesic ETA in the staging actor and the risk-adjusted envelope at binding. The staging margin obeys $0\le\delta\le W$. Each DAG vertex enters the released-task denominator even if it never unlocks. Proposition 1 below preserves the source statement, definitions and proof verbatim. Its construction assumes continuous travel, unlimited retries, immediate rebinding, nonblocking service and a stationary information state while idle. A robot already in the service disk has zero ETA under both estimators. All results refer to the contract and sender schedule specified here. Experimental throughput, calibration and transfer require separate measurements.

## Proposition 1. Frozen-state admission, starvation and connected-map separation

```latex
Fix an award opportunity at time $t$ and let $I_u(t) \subseteq \Rset$ denote the set of robots otherwise eligible to bid for open task $u$ (available, aware of $u$, and satisfying all ETA-independent rules). For any arrival-time estimator $\widehat{\tau}$ and assembly window $W > 0$, define the admitted bidder set and induced admissible coalition family:
\begin{equation}
  \left\{
  \begin{aligned}
    \Bset_u(t;\, \widehat{\tau},\, W) &= \bigl\{ i \in I_u(t) : \widehat{\tau}_i(u, t) \le W \bigr\}, \\
    \Ffam_u(B_{\mathrm{cand}}) &= \bigl\{ S \in \Cset_u : S \subseteq B_{\mathrm{cand}} \bigr\},
  \end{aligned}
  \right.
  \label{eq:admitted_sets}
\end{equation}
where $B_{\mathrm{cand}} \subseteq I_u(t)$ is a candidate bidder subset and $\Cset_u$ is the family of admissible covering coalitions from Eq.~\eqref{eq:coverage}. Write $\Bset_u^{\mathrm{E}} = \Bset_u(t;\, \widehat{\tau}^{\mathrm{E}},\, W)$ and $\Bset_u^{\mathrm{G}} = \Bset_u(t;\, \widehat{\tau}^{\mathrm{G}},\, W)$ for Euclidean-chord and obstacle-geodesic admission, respectively. Define the minimum feasible cohort arrival time for task $u$ at state $t$ as
\begin{equation}
  \tau_u^*(t;\, \widehat{\tau}) = \min_{\substack{S \in \Cset_u \\ S \subseteq I_u(t)}} \max_{i \in S} \widehat{\tau}_i(u, t),
  \label{eq:min_cohort_eta}
\end{equation}
where $\tau_u^*(t;\, \widehat{\tau})$ denotes the smallest bottleneck ETA across all admissible subsets $S \in \Cset_u$ contained in $I_u(t)$, taking $\tau_u^*(t;\, \widehat{\tau}) = \infty$ whenever no such subset exists.

\begin{proposition}[Monotonicity, exact starvation criterion, and obstacle-map separation]
\label{prop:separation}
At any frozen state $t$ with common eligible set $I_u(t)$ and positive nominal speeds $v_i > 0$:
\begin{enumerate}
  \item \textbf{Monotonicity.} The admitted sets satisfy $\Bset_u^{\mathrm{G}} \subseteq \Bset_u^{\mathrm{E}}$ and therefore $\Ffam_u(\Bset_u^{\mathrm{G}}) \subseteq \Ffam_u(\Bset_u^{\mathrm{E}})$, with equality $\Bset_u^{\mathrm{G}} = \Bset_u^{\mathrm{E}}$ if and only if no robot $i \in I_u(t)$ satisfies $\widehat{\tau}_i^{\mathrm{E}}(u, t) \le W < \widehat{\tau}_i^{\mathrm{G}}(u, t)$. For windows $0 < W_1 \le W_2$, $\Bset_u(t;\, \widehat{\tau},\, W_1) \subseteq \Bset_u(t;\, \widehat{\tau},\, W_2)$.
  \item \textbf{Exact starvation criterion.} Suppose task $u$ remains open until awarded, eligible idle robots remain stationary without competing work, the map, capabilities, and threshold stay fixed, and an exhaustive constructor awards a feasible team whenever $\Ffam_u(\Bset_u) \neq \varnothing$. Then $u$ is never awarded if and only if $\Ffam_u(\Bset_u) = \varnothing$, which is equivalent to $\tau_u^*(t;\, \widehat{\tau}) > W$.
  \item \textbf{Connected obstacle-map separating family.} For every integer $M \ge 1$ and corridor depth $L_{\mathrm{cor}} \ge 1$, there exists a connected four-neighbor obstacle grid with $2M$ robots of speed $v > 0$, $M$ tasks of duration $p > 0$ with point-arrival service disks ($\rho_u = 0$) released at $t_u^{\mathrm{rel}} = 0$ with common deadline $t_u^{\mathrm{dl}} = H = D/v + p$, detour path length $D = 2 L_{\mathrm{cor}} + 2$, and assembly window $W > 0$ satisfying $2 \le vW \le D/2$, such that:
  \begin{itemize}
    \item \emph{Hard geodesic screening with stationary idle robots} yields zero completions ($C = 0$, $N_0 = M$) even though Euclidean screening initially admits every traveler;
    \item \emph{Immediate unscreened work-conserving binding with persistent progress} completes all $M$ tasks at $H$ only after exactly $M(\lceil D/(vW) \rceil - 1) \ge \tfrac{1}{2} M \lceil D/(vW) \rceil$ assembly timeouts;
    \item \emph{Two-phase staged contracts} complete all $M$ tasks at $H$ with zero assembly timeouts ($C = M$, $N_0 = N_f = 0$).
  \end{itemize}
\end{enumerate}
\end{proposition}

\begin{proof}
(1) Every traversable graph path connecting $\vecb{x}_i(t)$ to $\vecb{q}_u$ obeys $d_{\Fspace}(\vecb{x}_i(t), \vecb{q}_u) \ge \|\vecb{x}_i(t) - \vecb{q}_u\|_2$ by the triangle inequality; because $z \mapsto \max(0, z - \rho_u)/v_i$ is nondecreasing for all $\rho_u \ge 0$ and $v_i > 0$, Eq.~\eqref{eq:eta_defs} gives $\widehat{\tau}_i^{\mathrm{G}}(u, t) \ge \widehat{\tau}_i^{\mathrm{E}}(u, t)$. Any $i \in \Bset_u^{\mathrm{G}}$ therefore satisfies $\widehat{\tau}_i^{\mathrm{E}}(u, t) \le \widehat{\tau}_i^{\mathrm{G}}(u, t) \le W$, giving $\Bset_u^{\mathrm{G}} \subseteq \Bset_u^{\mathrm{E}}$ and preserving inclusion under $\Ffam_u(\cdot)$. Equality fails precisely when some $i \in I_u(t)$ lies in $\Bset_u^{\mathrm{E}} \setminus \Bset_u^{\mathrm{G}}$. Monotonicity in $W$ follows identically.

(2) If $\Ffam_u(\Bset_u) \neq \varnothing$, the exhaustive constructor awards a team at the first opportunity. If $\Ffam_u(\Bset_u) = \varnothing$, no award occurs at the first opportunity; because idle robots remain stationary and no external event alters the state, induction shows $\Ffam_u(\Bset_u) = \varnothing$ at every subsequent opportunity. Equivalence to $\tau_u^*(t;\, \widehat{\tau}) > W$ holds because $\exists S \in \Cset_u$ with $S \subseteq \Bset_u$ if and only if $\min_{S \in \Cset_u,\, S \subseteq I_u(t)} \max_{i \in S} \widehat{\tau}_i(u, t) \le W$.

(3) Construct a comb-shaped connected grid by keeping vertical columns $(4j, y)$ and $(4j + 2, y)$ for $j \in \{0, \dots, M-1\}$ and $0 \le y \le L_{\mathrm{cor}}$, joined solely by a top horizontal corridor at $y = L_{\mathrm{cor}}$ spanning $x \in [0, 4(M-1)+2]$; all other cells are obstacles. Place task $j$ at $(4j+2, 0)$ requiring two distinct skills $(\alpha_j, \beta_j)$, a resident robot carrying $\beta_j$ at $(4j+2, 0)$, and its unique complementary traveler carrying $\alpha_j$ at $(4j, 0)$. The direct chord between endpoints has length $2 \le vW$, whereas every traversable path from $(4j, 0)$ to $(4j+2, 0)$ must ascend to $y = L_{\mathrm{cor}}$, move horizontally by at least $2$, and descend to $y = 0$, giving unique shortest length $D = 2 L_{\mathrm{cor}} + 2 \ge 2vW$.
Under hard geodesic screening with stationary idle robots, each traveler has $\widehat{\tau}^{\mathrm{G}} = D/v > W$, so $\tau_j^* = D/v > W$ and Part~(2) gives $C = 0$ and $N_0 = M$.
Under immediate unscreened work-conserving binding with persistent progress, each pair binds at $t = 0$; each failed attempt advances the traveler by $vW$ before timing out after $W$, immediately rebinding until the smallest integer $n$ with $nvW \ge D$, namely $n = \lceil D/(vW) \rceil$. Hence each of the $M$ disjoint pairs incurs exactly $\lceil D/(vW) \rceil - 1$ timeouts, totaling $M(\lceil D/(vW) \rceil - 1) \ge \tfrac{1}{2}M\lceil D/(vW) \rceil$ since $\lceil D/(vW) \rceil \ge 2$.
Under two-phase staged contracts, each traveler sets soft intention $g = j$ at $t = 0$, travels along its disjoint route without reservation, enters the $(W - \delta)$ envelope at $t_b = D/v - (W - \delta)$ (or upon arrival if $\delta = W$), binds atomically with its resident, and completes service at $D/v + p = H$ with zero timeouts.
\end{proof}
```

## Theorem 2. Loss propagation in a precedence DAG

```latex
\begin{theorem}[Precedence-DAG cascading starvation amplification]
\label{thm:dag-cascade}
Let $G_{\mathrm{DAG}}=(\Uset,\mathcal E_{\mathrm{prec}})$ be a finite DAG with $M=|\Uset|$. A released vertex $u$ unlocks exactly when every $w\in\mathrm{Pa}(u)$ has completed. Let $\mathrm{Desc}(u)=\{v:u\rightsquigarrow v\}$ use paths of positive length. Only unlocked tasks can bind. After a finite integer budget $K_{\mathrm{retry}}\ge1$ of failed attempts the task permanently aborts. Completion and abort are mutually exclusive terminal states.

\emph{(a) Deterministic loss.} Let $F$ contain precisely the tasks permanently aborted by exhausting attempts by the cutoff. Then
\[
 M-C\ \ge\ |D_F|\ \ge\ |F|,\qquad
 D_F=\bigcup_{u\in F}(\{u\}\cup\mathrm{Desc}(u)).
\]
All vertices in $D_F$ remain permanently unfinished. The second inequality is strict exactly when an aborted task has a descendant. With feasible service of every vertex outside $D_F$, the first inequality can be attained.

\emph{(b) Survival.} Suppose each newly unlocked task receives attempts until first success or budget exhaustion, with adequate time and resources, and all potential attempts across all tasks fail independently with probability $q\in(0,1)$. Write $p_{\mathrm{ab}}=q^{K_{\mathrm{retry}}}$ and $s=1-p_{\mathrm{ab}}$. A serial chain of $L\ge1$ tasks finishes with probability $s^L$ and its expected completion count is
\[
 \mathbb E[C_{\mathrm{chain}}]=\frac{s}{p_{\mathrm{ab}}}(1-s^L).
\]
In particular, for the unseen lengths $L=4,5$, the completion probabilities are $s^4,s^5$ and the expected counts are respectively $s+s^2+s^3+s^4$ and $s+s^2+s^3+s^4+s^5$. A join with $d$ initially unlocked independent root parents unlocks with probability $s^d$ and completes with probability $s^{d+1}$. For an unlimited retry budget, independent failures with $q<1$ and an unbounded time horizon give $s=1$ almost surely. The finite chain then completes all $L$ vertices and the apparent singularity in the rational expectation is removable by its finite-sum form. A wall-clock deadline needs a separate time model. For a two-parent V these are $s^2$ and $s^3$. In the four-vertex diamond (three topological levels) $u_0\to u_1,u_2$ and $u_1,u_2\to u_3$, both branches must finish. The join unlocks with probability $s^3$, the diamond finishes with probability $s^4$, and $\mathbb E[C_{\mathrm{diamond}}]=s+2s^2+s^4$.

\emph{(c) Constructive separation.} For all $M_c,L\ge1$ there is a connected point-arrival instance of $M_c$ disjoint $L$-task chains, and for each $M_c\ge1$ another instance of $M_c$ disjoint two-parent V's. With one attempt per task, stationary hard geodesic screening and immediate unscreened binding both give $C=0$. Stationary screening gives $N_0=M$. Staging completes all $M$ tasks with zero timeouts. Here $M=M_cL$ for chains and $M=3M_c$ for V's.
\end{theorem}
\begin{proof}
(a) The first child on any path from an abort cannot unlock. Induction on path length propagates noncompletion. Counting the union once handles a join reached from several aborts. An actually aborted task had to unlock before its first attempt, so none of its strict ancestors could be aborted. Thus $F$ is an antichain and each strict descendant of an abort is outside $F$. If a separate rule cancels locked tasks and also labels them aborted, the general strictness condition becomes $D_F\setminus F\ne\varnothing$. For tightness, fail all attempts on $F$ and complete all feasible vertices outside $D_F$ in topological order. No vertex outside $D_F$ has a parent in $D_F$.

(b) Pre-sample $K_{\mathrm{retry}}$ independent Bernoulli trials per vertex. Its potential success means at least one trial succeeds, an event of probability $s$. The $j$th chain task completes exactly when the first $j$ such independent events occur. Summing indicator expectations gives $\sum_{j=1}^L s^j=s(1-s^L)/(1-s)$, and $s^L=\exp(L\log s)$ decays exponentially. The join needs all $d$ root successes to unlock and one more independent success to complete. With general shared ancestry the unlock exponent counts \emph{distinct} strict ancestors, which excludes double counting a shared upstream task. In particular the diamond completion indicators are $X_0,X_0X_1,X_0X_2,X_0X_1X_2X_3$ for independent potential-success bits $X_j$. Linearity of expectation gives the diamond count even though the observed branch completions are correlated. The companion sums all 16 masks with their Bernoulli weights and checks the complete count distribution.

(c) Put one distinct comb gadget from Proposition~\ref{prop:separation} at each vertex, all joined by the common top corridor, with private skills, resident and traveler per vertex. Use $2\le vW\le D/2$, $p_u=p_*>0$ throughout, and deadline $H=d_{\max}(D/v+p_*)$, where $d_{\max}=L$ for chains and $2$ for V's. All tasks have $t_u^{\mathrm{rel}}=0$ and become eligible only when unlocked. Under stationary screening no root binds. Under immediate binding each root fails at $W<D/v$ and aborts. All descendants remain locked. The chain instance incurs $M_c$ timeouts and the V instance $2M_c$. For staging, each level unlocked at $a$ binds at $a+D/v-(W-\delta)$, assembles at $a+D/v$, and finishes at $a+D/v+p_*$. The private routes and resources allow all vertices of that level to run concurrently. Induction on levels gives the stated deadline and zero timeouts under nominal travel and atomic binding.
\end{proof}
```

## Theorem 3. Wireless commits and fenced task-site leases

```latex
\begin{theorem}[Spatial partition and quorum-first task-site leases]
\label{thm:qf-cas}
A proposal names a task, coordinator, fresh epoch and team of $k\ge1$ members. Put $n=k-1$, $p=p_{\mathrm{loss}}\in[0,1)$. Robot-exclusion means no robot is bound to two proposals at the same instant. Task-uniqueness means no two distinct proposals for a task have overlapping time intervals during which each has at least one bound member. A dual-full split means both entire teams are simultaneously bound. Coordinator decision, full delivery and physical task completion are distinct events.

\emph{(a) Local leases.} Condition on election, leases/eligibility valid through scheduled deliveries, in-range links, sufficient time and no contention. Each peer has one directional PROPOSE reception, one return ACK and $1+r$ timely COMMIT opportunities ($r\ge0$ integral). All link-copy outcomes are independent. Then
\begin{align*}
 P_{\mathrm{full}}&=(1-p)^{2n}(1-p^{1+r})^n,\\
 P_{\mathrm{partial}}&=(1-p)^{2n}[1-(1-p^{1+r})^n]\le (1-p)^{2n}n p^{1+r}.
\end{align*}
Partial includes a coordinator alone after decision when $n>0$. Exclusive local leases ensure robot-exclusion. Under local election with no common task arbiter, a protocol that lets an isolated eligible team commit admits a task-uniqueness counterexample at $p=0$ if $2v_{\max}(W-\delta)>R_{\mathrm{comm}}$. Even a half-range eligibility gate admits one for $0<p<1$.

\emph{(b) Fenced site.} Assume non-Byzantine participants, authentic grant provenance and a site that retains its state. Each task has a linearizable register $(\mathrm{holder},\mathrm{epoch},F_{\mathrm{site}},\mathrm{committed})$. A grant is exclusive until expiry or an irreversible terminal state. Retries of the same tuple preserve expiry. A positive OK certifies precisely that tuple. Stale or mismatched replies, votes and commits are ignored. Epochs do not repeat while old messages can be accepted. The site retains the grant even if every commit mark is lost. Only a matching live grant can set the mark. Physical completion atomically makes the site permanently terminal if once-only service is required. Robot state changes are atomic: prepare only when free, bind only under a matching live ballot and decision, and hold at most one binding. Release removes authorization to rebind via duplicate COMMITs.

Use half-open leases and common absolute timestamps. For each participating monotone clock $c_j(t)$, including the site's, $|c_j(t)-t|\le\Delta_{\mathrm{clk}}$. Each robot rejects all binds at $c_i(t)\ge F_{\mathrm{robot}}$ and any still-active binding ends by that instant, including physical enforcement lag. Budget the hard horizon beyond the latest decision, assembly and service tail, $F_{\mathrm{robot}}>t_{\mathrm{dec,max}}+W+p_u$, and beyond the latest possible COMMIT delivery. Here the numerical comparison uses a common time coordinate. To promise a full service opportunity on skewed clocks, also ensure the earliest true robot expiry exceeds any required true-time service/delivery deadline, including monitor lag. Safety only requires the hard-release and stale-message rules. Set
\[
 F_{\mathrm{site}}=F_{\mathrm{robot}}+2\Delta_{\mathrm{clk}}.
\]
Then every admissible event trace has zero robot double-bookings and zero task split-brains under arbitrary asymmetric drops, duplicates, delays, and reordering. This includes correlated or time-varying obstacle wall-attenuated NLOS channels as well as out-of-range links. No independence or symmetry is needed for this part. For a binding allowed to last until the robot fence, $2\Delta_{\mathrm{clk}}$ is the sharp uniform clock guard. A site-only lease covering $W$, or a missing skew guard, can permit a dual-full split.

\emph{(c) Conditional idle grants.} Condition on a grant, no competing grants or subsequent vetoes, and timely delivery of any undropped scheduled copy. An eager site's grant event is independent of peer PROPOSE/ACK outcomes. In quorum-first CAS all $n$ ACKs precede ACQUIRE. Assume exactly $1+r_{\mathrm{ok}}$ independent usable OK copies per grant, including any echoes counted in that budget. Then
\begin{align*}
 P^{\mathrm{Eager}}_{\mathrm{zombie}}&=1-(1-p)^{2n}(1-p^{1+r_{\mathrm{ok}}}),\\
 P^{\mathrm{QF}}_{\mathrm{zombie}}&=p^{1+r_{\mathrm{ok}}},\\
 P^{\mathrm{Eager}}_{\mathrm{zombie}}-P^{\mathrm{QF}}_{\mathrm{zombie}}
  &=(1-p^{1+r_{\mathrm{ok}}})[1-(1-p)^{2n}].
\end{align*}
The difference is positive for $n\ge1$, $0<p<1$, and zero at $n=0$ or $p=0$.
\end{theorem}

\begin{proof}
(a) All $2n$ prepare-direction receptions must succeed to decide. Given this event each peer misses all COMMIT copies with probability $p^{1+r}$. Independence across peers gives both products. The union bound over missed peers gives the inequality. For $n=0$ the empty products give $(1,0)$. On each robot the only transition into bound consumes its matching live vote, and no second vote can be held while bound.

For a range witness use a point task in free space, two disjoint covering pairs of speed $v_{\max}$, and $R_{\mathrm{comm}}/2<a<v_{\max}(W-\delta)$. Put pair centers at $(-a,0),(a,0)$ about the origin, with sufficiently small within-pair offsets preserving all strict inequalities. Hold positions through election and delivery. Each component sees its own minimum-ID coordinator, sufficient capabilities and a gate-valid ETA. Both commit before moving. For a half-range witness place all four strictly within $R_{\mathrm{comm}}/2$ of the origin. Drop cross-team directed election beacons, deliver internal beacons and protocol messages, and obtain the same two decisions. This finite pattern has positive probability $p^{a_0}(1-p)^{b_0}$ for finite drop and reception counts $a_0,b_0$. Physical clique connectivity does not impose shared reception. A protocol that requires a designated global voter or abstains on a missing roster lies outside this local progress model.

(b) Serialize grants at the site. A robot still bound in an old epoch at true time $t$ satisfies $t<F_{\mathrm{robot}}+\Delta_{\mathrm{clk}}$. The earliest true time $t'$ at which the site can regrant satisfies $t'\ge F_{\mathrm{site}}-\Delta_{\mathrm{clk}}\ge F_{\mathrm{robot}}+\Delta_{\mathrm{clk}}$. The intervals are disjoint even at equality. The terminal marker forbids regrant. Stale OK/COMMIT cannot extend these intervals. Induction over grants gives task-uniqueness, and the local induction from (a) applies across tasks. Represent each inbound packet by a guarded receive transition. A wall-dependent omission suppresses that transition, an asynchronous channel can postpone or repeat it, and a received stale copy fails its guard. These choices never create a grant, reuse an epoch, or bypass the local ballot and hard fence. Thus the invariant also holds for each realization of directed NLOS losses regardless of the wall-loss probabilities. Perpetual loss may prevent all decisions. The probability laws in (a) and (c) retain their independent-copy hypotheses.

For a short-lease witness let $W=8$, $p_u=2.6$, the first grant occur at $0.2$, the late decision at $1.2$, the old team become fully bound by $1.3$ and final physical arrival occur at $9.2$. Service lasts until $11.8$. Drop all old site COMMITs and delay the first usable OK until the late decision. With synchronized clocks a site-only expiry of $0.2+8=8.2$ permits a disjoint prepared pair to acquire and fully bind by $8.4$. This creates two simultaneously full teams. Shortening both the site and robot fences together can instead force early service termination.

For a skew-only witness use $F_{\mathrm{robot}}=F_{\mathrm{site}}=12$, $\Delta_{\mathrm{clk}}=0.5$, the same old schedule, slow old robots and a fast site. The old decision occurs by true time $1.3$ and the latest old COMMIT by $1.3$, so $1.3+8+2.6<12$. Old-team clock readings are even earlier. The earliest true site expiry is $11.5$. A second prepared team can fully bind by $11.7$ while the first still serves until $11.8$. Its new grant carries its own later expiry. More generally, a guard $g<2\Delta_{\mathrm{clk}}$ leaves a possible interval of length $2\Delta_{\mathrm{clk}}-g$ between earliest site expiry and latest old robot fence. Opposite extreme offsets attain both endpoints. If old bindings may persist up to the fence and new grants can be acted on arbitrarily promptly, a sufficiently fast regrant within that interval gives a split. A separately known earlier physical release time or minimum regrant latency can permit a smaller guard. If an independent global bound $U$ certifies actual release and $F_{\mathrm{robot}}-\Delta_{\mathrm{clk}}\ge U$, the earliest site expiry at a zero guard already covers $U$. The sharpness claim uses the hard-fence bound alone.

(c) An eager grantee decides exactly when the peer handshakes succeed and at least one OK arrives. For a quorum-first grantee the peer event has already occurred. Complements and factorization give the three expressions. Both factors are strictly positive on the stated interior. With $p=2/5$ and $r_{\mathrm{ok}}=2$, QF risk is $8/125=0.064$. Eager risks are $2072/3125=0.66304$ and $68648/78125=0.8786944$ for one and two peers. The exact eager/QF ratios are $259/25=10.36$ and $8581/625=13.7296$. An idle grant can persist for $F_{\mathrm{site}}-t_{\mathrm{acq}}$ in the common/site clock, or at most $F_{\mathrm{site}}+\Delta_{\mathrm{clk}}-t_{\mathrm{acq}}$ when $t_{\mathrm{acq}}$ denotes true time. These conditional probabilities do not imply a mission throughput ordering.
\end{proof}

\begin{remark}
In the two-ACQUIRE implementation a successful duplicate earns one extra immediate OK. If all would be timely, conditional on at least one independently delivered ACQUIRE, the probability that both reached the site is $(1-p)/(1+p)$. With three ordinary OKs the corresponding idealized zombie risk is $p^3[1-(1-p)^2/(1+p)]$. With variable usable copies, condition on request history and deadline before multiplying OK loss probabilities.
\end{remark}
```

## Proposition 4. Binding margins and accounting

```latex
\begin{proposition}[Safe binding envelope, handshake latency and mission accounting]
\label{prop:safety}
Let $S\in\Cset_u$ pass the gate $\widehat{\tau}_i^{\mathrm G}\le W-\delta$ at a common certificate snapshot, $W>0$, $0\le\delta\le W$. Each certified residual route is realizable, early arrivals wait through service, and its traversal takes at most $\widehat{\tau}_i^{\mathrm G}/(1-\epsilon)$, $0\le\epsilon<1$. Any motion or state change between the snapshot and activation preserves this bound, or a fresh gate is applied. Let $\tau_{\mathrm{hs}}\ge0$ bound the handshake or delayed-start time charged \emph{inside} the relevant assembly budget, and $h=\Delta t_{\mathrm{tick}}>0$ be the monitor period. Presence at expiry wins. The following sharp buffers correspond to their respective timing models:
\begin{align*}
 \delta_{\mathrm{cont}}&=\epsilon W+(1-\epsilon)\tau_{\mathrm{hs}},\\
 \delta_{\mathrm{aligned}}&=W-(1-\epsilon)\big[h\lfloor W/h\rfloor-\tau_{\mathrm{hs}}\big],\\
 \delta_{\mathrm{async}}&=\epsilon W+(1-\epsilon)(h+\tau_{\mathrm{hs}}).
\end{align*}
Nonempty worst-case gates require $\tau_{\mathrm{hs}}\le W,\ \tau_{\mathrm{hs}}\le h\lfloor W/h\rfloor,\ h+\tau_{\mathrm{hs}}\le W$, respectively. The aligned model anchors the sampling lattice to the budget origin. The asynchronous model permits arbitrary independent observation lag in $[0,h]$. A configured handshake charge such as $0.2\,\mathrm{s}$ can be substituted for $\tau_{\mathrm{hs}}$ only when it bounds the delay charged to this assembly budget. Arbitrarily delayed or lost packets provide no finite liveness deadline. When the entire handshake precedes $t_b$ and a fresh snapshot starts the award-relative clock, set its charged component to zero. This recovers $\epsilon W$, $\epsilon W+(1-\epsilon)(W\bmod h)$ and $\epsilon W+(1-\epsilon)h$.

For one open task with an available covering team $S^*$ following simultaneous, interference-free routes, let $T=\max_{i\in S^*}\widehat{\tau}_i^{\mathrm G}(u,t)$. Assume the same worst-case progress bound throughout staging and binding, continued availability, waiting at the disk, and a successful binding opportunity. Under nominal continuous motion and atomic binding,
\[
 t_b=t+\max\{0,T-(W-\delta)\},\qquad
 t+T+p_u\le t_u^{\mathrm{dl}}
\]
suffice for timely completion. Under bounded slowdown a sufficient continuous deadline is $t+T/(1-\epsilon)+p_u$ or later. In this paragraph the service duration is continuous once service starts. If the end of service must also be confirmed on the same grid as its start, replace $p_u$ throughout the aligned completion bounds by $h\lceil p_u/h\rceil$. For example, a single pre-service pause then gives $t+h\lceil(T/(1-\epsilon)+\tau_{\mathrm{hs}})/h\rceil+h\lceil p_u/h\rceil$. With $t$ on the tick lattice and tick-aligned service start this becomes $t+h\lceil T/[(1-\epsilon)h]\rceil+p_u$. If an extra handshake can suspend progress for $\tau_{\mathrm{hs}}$, add it to the time before service observation: in continuous time use $t+T/(1-\epsilon)+\tau_{\mathrm{hs}}+p_u$ and on aligned ticks use $t+h\lceil (T/(1-\epsilon)+\tau_{\mathrm{hs}})/h\rceil+p_u$. These single-rounding expressions assume that activation and travel can be scheduled before the final recognition sample, with at most the one stated handshake stall. For arbitrary observation lag use $t+T/(1-\epsilon)+\tau_{\mathrm{hs}}+h+p_u$.

At a common cutoff, $C=M-N_0-N_f$ and $\Delta C=-\Delta N_0-\Delta N_f$ for matched releases. For one successful contract with constant membership bound throughout $[t_b,t_b+A_u+p_u)$, $A_u=t_u^{\mathrm{joint}}-t_b$ with joint time measured at service recognition, the reservation occupancy is $C_{\mathrm{occ}}(u)=|S|(A_u+p_u)$ robot-seconds.
\end{proposition}

\begin{proof}
Let $m_\tau=\max_i\widehat{\tau}_i^{\mathrm G}$. The latest relative physical readiness is $a=\tau_{\mathrm{hs}}+(W-\delta)/(1-\epsilon)$. Continuous readiness requires $a\le W$. Under aligned sampling $h\lceil a/h\rceil\le W$ iff $a\le h\lfloor W/h\rfloor$. Arbitrary lag requires $a+h\le W$. Solving yields the three buffers. Equality is safe by the tie rule. A member with $m_\tau=W-\delta$ attaining the slowdown bound, whole allowed handshake stall and worst allowed observation lag gives failure for each strictly smaller feasible buffer. For strictly periodic unaligned sampling a lag approaching $h$ suffices for sharpness. With no charged handshake the historical conservative margin $\epsilon W/(1-\epsilon)+h$ exceeds the asynchronous sharp threshold by $\epsilon^2W/(1-\epsilon)+\epsilon h$ and suffices whenever it is at most $W$.

For nominal staging the residual bottleneck after $s$ seconds is at most $(T-s)_+$. At the proposed binding time this is at most $W-\delta$, and service finishes by $t+T+p_u$. Under slowdown, all members can reach and wait in the disk by $t+T/(1-\epsilon)$, or by that time plus the stipulated stall. Bind upon entering the certified gate with the appropriate buffer or when all are present. The first eligible sample at or after continuous readiness gives the ceiling expression. For an aligned handshake starting only after a separately rounded full-arrival observation, two lattice roundings may be needed: $t+h\lceil T/[(1-\epsilon)h]\rceil+h\lceil\tau_{\mathrm{hs}}/h\rceil+p_u$ is sufficient in that convention. A permanently lost grant or a blocking route violates the reachability hypotheses.

Finally every released task belongs to exactly one of completed, never awarded, or awarded and unfinished. Summing the partition or subtracting two partitions proves the identities. Integrating $|S|$ over the specified interval gives the occupancy. If wireless membership accumulates at different times or a proposal partially commits, integrate actual bound cardinality over time; the constant-team formula requires its stated occupancy interval.
\end{proof}
```

## Proposition 5. Team risk and detection during staging

```latex
\begin{proposition}[Team residuals, clipped adaptive risk feedback and pre-contract detection]
\label{prop:team-risk}
Index one uninterrupted controller stream by its $T\ge1$ settled, scored contracts, including each retried contract separately. Freeze the point predictions $b_i$ at award, indexed by its designated team $S$. Write $\tau_i^{\mathrm{real}}$ for elapsed time to first arrival from binding. For a still-unobserved arrival the latent time is the time that would be seen under continued execution, possibly $+\infty$. The additive score for complete observations and the surrogate for a timeout are
\begin{align*}
 s_c &= \max_{i\in S}(\tau_i^{\mathrm{real}}-b_i),\\
 s_c^{\mathrm{cens}}&=\max\!\left(\{\tau_i^{\mathrm{real}}-b_i:i\text{ arrived}\}
                  \cup\{W-\max_{i\in S}b_i\}\right).
\end{align*}
On a genuine right-censor at $W$ with at least one member still missing, $s_c^{\mathrm{cens}}\le s_c$. In a service interruption after all members arrived separately, the same formula defines an operational timeout penalty.

For dimensionless residuals set $D(b)=\max(0.5\,\mathrm{s},b)$ and $g_W(b)=(W-b)/D(b)$, with $b\ge0$. Replace each observed residual by $(\tau_i^{\mathrm{real}}-b_i)/D(b_i)$ and the timeout fallback by $g_W(\max_i b_i)$. The resulting surrogate is likewise bounded by the maximum of the latent member scores on genuine right-censors. The rolling order statistic can be computed on either score scale with up to 32 records.

Let $E_t=\mathbf1[\text{settled contract }t\text{ timed out}]$, $a=\alpha_{\min}<b=\alpha_{\max}$ in $[0,1]$, $\alpha_1\in[a,b]$, $\gamma>0$ the ACI step size, and $\alpha_*=\alpha_{\mathrm{target}}\in(0,1)$. Set $z_t=\alpha_t+\gamma(\alpha_*-E_t)$, $\alpha_{t+1}=\mathrm{clip}(z_t,a,b)$, $L_t=(a-z_t)_+$, $U_t=(z_t-b)_+$. The exact pathwise identity is
\[
 \overline E_T-\alpha_*=
 \frac{\alpha_1-\alpha_{T+1}+\sum_{t=1}^{T}(L_t-U_t)}{\gamma T}.
\]
Consequently the excess-risk bound uses $(b-a+\sum L_t)/(\gamma T)$, and the two-sided absolute bound uses $(b-a+|\sum(L_t-U_t)|)/(\gamma T)$. If upper projection is inactive and no update starting strictly above $a$ overshoots below $a$, then
\[
 \left|\overline E_T-\alpha_*\right|\le
 \frac{b-a}{\gamma T}+
 (1-\alpha_*)\frac1T\sum_{t=1}^T\mathbf1[\alpha_t=a,\ E_t=1].
\]
Replacing $1-\alpha_*$ by $1$ yields the proposed floor-indicator inequality under these hypotheses. If neither projection is active, the endpoint term alone suffices. The floor-indicator inequality can fail even with enforced non-timeout at the floor and without upper clipping.

For both controller settings $a=0.005$. For $(\gamma,b)=(0.02,0.50)$ and $(0.05,0.30)$ the endpoint terms $(b-a)/(\gamma T)$ are respectively $99/(4T)$ and $59/(10T)$. Their ratio is $495/118=4.194915\ldots$. Projection contributes the additional signed path-dependent term above, so these constants alone cannot certify the same factor of reduction in realized timeouts or in the full excess-risk bound. For example, a stream of timeouts beginning at the floor has $\overline E_T=1$ at either setting.

For pre-contract detection take an aligned 1 Hz sequence of consecutive eligible Phase-1 displacement measurements, each equal to a constant ratio $\rho_{\mathrm{true}}<\rho_{\mathrm{thr}}$. With initial $\hat\rho_0=1\ge\rho_{\mathrm{thr}}$, $0<\lambda<1$ and update $\hat\rho_k=(1-\lambda)\hat\rho_{k-1}+\lambda\rho_{\mathrm{true}}$, the first strictly subthreshold sample and the confirmation after $m\ge1$ consecutive subthreshold observations are
\[
 k_\times=1+\left\lfloor\frac{\log[(\rho_{\mathrm{thr}}-\rho_{\mathrm{true}})/(\hat\rho_0-\rho_{\mathrm{true}})]}{\log(1-\lambda)}\right\rfloor,\qquad
 k_{\mathrm{det}}=k_\times+m-1.
\]
Detection occurs before binding if all these observations occur and are processed during staging before binding. Positive staging length alone cannot guarantee it.
\end{proposition}

\begin{proof}
Every observed residual is at most the latent maximum. For a missing member $j$, $\tau_j^{\mathrm{real}}\ge W$ implies $W-\max_i b_i\le W-b_j\le\tau_j^{\mathrm{real}}-b_j$. On the multiplicative scale $g_W$ is continuous and nonincreasing: its slopes below and above the denominator floor $c=0.5\,\mathrm{s}$ are $-1/c$ and $-W/b^2$, respectively. Thus, for a missing member $j$, $g_W(\max_i b_i)\le g_W(b_j)\le(\tau_j^{\mathrm{real}}-b_j)/D(b_j)$. The upper tail can be arbitrarily larger than the surrogate. For example a single member with $b_1=0$ and latent arrival $W+B$ gives a gap $B$ for any $B>0$. If all members arrived by $W$ and subsequently lose joint presence, the missing-member argument does not apply.

Projection gives $\alpha_{t+1}=\alpha_t+\gamma(\alpha_*-E_t)+L_t-U_t$. Sum, rearrange and bound the endpoint difference. With no upper overshoots or lower overshoots from the interior, $L_t=\gamma(1-\alpha_*)\mathbf1[\alpha_t=a,E_t=1]$. Generally the lower residual also contains $[a-\alpha_t+\gamma(1-\alpha_*)]_+\mathbf1[\alpha_t>a,E_t=1]$. Each upper residual occurs on a non-timeout. Thus a timeout at the floor has an exact coefficient, but it does not exhaust the projection error. For a counterexample use $(a,b,\gamma,\alpha_*)=(0.1,0.5,0.1,0.25)$, $\alpha_1=a$, and repeat $(0,1)$ ten times. The states alternate between $0.1$ and $0.125$; from the latter the raw update is $0.05$. The floor never times out. Yet $|\overline E_{20}-0.25|=0.25>0.20=(b-a)/(\gamma T)$. The same alternating trajectory at the reference gains $a=0.005$, $b=0.5$, $\gamma=0.02$, $\alpha_*=0.05$ gives discrepancy $0.45>0.02475$ at $T=1000$. This synthetic trajectory uses the legacy ACI parameters only. For the other boundary, a stream of non-timeouts starting at $b$ remains at $b$ forever. Its absolute discrepancy is $\alpha_*$ while its excess risk is negative.

The unprojected ACI recursion of Gibbs and Cand\`es (2021, Proposition~4.1) telescopes directly, with nonstandard extreme quantiles enforcing its state bound. Here the update is projected and the response is an operational outcome. For $0<\alpha_t<1$, the finite rolling rank $\min\{n,\lceil(n+1)(1-\alpha_t)\rceil\}$ caps the infinite-quantile rank exactly when $\alpha_t<1/(n+1)$; it selects the sample maximum whenever $\alpha_t<2/(n+1)$ (for $n=1$ always on the usual interior). A small $n$ can limit adaptation without forcing a floor hit. For example, $n=19$, $\alpha_t=0.05$ selects rank 19 without capping an out-of-range rank. Feedback on selected awards, censored scores, and finite histories gives no unconditional exchangeable-coverage certificate. For reference, with exchangeable complete continuous scores and a new score exchangeable with the $n$ calibration scores, using their maximum gives exceedance probability $1/(n+1)$ by rank symmetry. With missing or deferred settlements, wall-clock ticks or per-mission resets cannot replace the settlement index in the identity.

Induction solves the EMA as $\hat\rho_k=\rho_{\mathrm{true}}+(\hat\rho_0-\rho_{\mathrm{true}})(1-\lambda)^k$. Taking logs reverses the inequality upon division by $\log(1-\lambda)<0$. The strict crossing needs the smallest integer strictly greater than the ratio, including at exact equality. Subsequent observations stay below the threshold. At $\lambda=1$ crossing is at the first sample and confirmation at sample $m$; at $\lambda=0$ an initially healthy estimate never crosses. For $(\lambda,\rho_{\mathrm{true}},\rho_{\mathrm{thr}})=(0.35,0.50,0.70)$ the first three estimates are $0.825,0.71125,0.6373125$. For $m=3$, crossing occurs at tick 3 and confirmation at tick 5. At constant speed $\rho_{\mathrm{true}}v_i>0$ on an uninterrupted straight segment, $L_{\mathrm{stage}}>\rho_{\mathrm{true}}v_i k_{\mathrm{det}}\,(1\,\mathrm{s})$ is sufficient for geometric duration if the whole segment is used and binding waits. The estimator must also receive eligible observations. For a near-goal observation filter, suppose that the guard requires remaining waypoint distance $>v_i\Delta t+0.2$ at the start of each used interval. If the segment ends at the sole waypoint, a sufficient strict length for $k_{\mathrm{det}}$ eligible seconds is $(k_{\mathrm{det}}-1)\rho_{\mathrm{true}}v_i\,(1\,\mathrm{s})+v_i\,(1\,\mathrm{s})+0.2\,\mathrm{m}$ exceeded by any positive amount. The last interval starts closest to the waypoint, so it suffices to apply the waypoint guard there. Turns, missing eligible ticks or earlier binding change wall-clock latency.
\end{proof}
```

## Proposition 6. Actor cost and wireless frame budgets

```latex
\begin{proposition}[Dense actor complexity and grid-independent wire bounds]
\label{prop:complexity}
Let $n=N_{\mathrm{vis}}$ and $m=M_{\mathrm{vis}}$ be the robot and task counts in $\Ggraph_i(t)$, $d$ the hidden width, $H_{\mathrm{att}}$ the fixed head count and $d_h=d/H_{\mathrm{att}}$. With fixed depth, fixed feature dimensions, constant hidden width in the edge MLP, node feed-forward width proportional to $d$, dense attention and precomputed edge features, the per-actor forward cost is
\[
 T_{\mathrm{actor}}(n,m,d)=\Theta((n^2+m^2+nm)d+(n+m)d^2).
\]
Use $d_{\mathrm{crit}}$ for the longest remaining downstream edge count and $f(x)=x/(x+2)$ for its encoding. For all $x\ge0$, $f(0)=0$, $0\le f(x)<1$, $f'(x)=2/(x+2)^2>0$, and $\lim_{x\to\infty}f(x)=1$. Thus a fixed depth has the same encoding at every graph size and training depth. Multiplying the depth itself generally changes the value. A second feature $|\mathrm{Desc}(u)|/\max(1,M)$ lies in $[0,1)$ on a nonempty DAG, since a strict descendant is a different vertex. Both features vanish at a leaf.
For the specified actor $F_{\mathrm T}=26,d=64,H_{\mathrm{att}}=4$, the parameter count is $110{,}222$. A staging intention occupies $K_s+3$ scalar slots given a synchronized header supplying sender identity and tick.

For a $k$-member proposal using one PROPOSE broadcast, up to $k-1$ ACKs, two ACQUIREs, three OKs total, and three standalone robot COMMIT broadcasts plus one beacon carrying a COMMIT, the enumerated categories occupy at most
\[
 1+(k-1)+2+3+(3+1)=k+9
\]
transmitted frames. This is a full bound for a variant capped at \emph{these} messages. For the specified two-ACQUIRE QF-CAS schedule with at most one delivery per recipient per transmission, the full bound is $k+13$ physical frames attributable to the proposal including the shared beacon, or $k+12$ incremental standalone frames above regular beacon traffic. All three bounds are independent of $G_{\mathrm{grid}}$.
\end{proposition}

\begin{proof}
One within-type and bidirectional cross-attention sweep has $n^2+m^2+2nm$ ordered score/value pairs. Each has total head dimension $d$. Repetition a fixed number of times preserves the order. The constant-hidden-width edge MLP costs $O(nmd)$; node projections and feed-forward maps cost $\Theta((n+m)d^2)$. The task pointers add at most $O(md^2)$ including the task projection, with $O(md)$ for their final scoring. Since $4(n^2+m^2+nm)-3(n+m)^2=(n-m)^2\ge0$, the attention order dominates when $d=O(n+m)$. The critic is absent at execution. Computing skill deficits can add $O(nmK_s)$ preprocessing, and route planning has separate grid-dependent cost.

Write $P(a,b)=(a+1)b$ for a biased affine map from $a$ to $b$ features. A block contains four $64\to64$ projections, two layer norms each with $2d$ parameters and a $64\to32\to64$ feed-forward map. Four distinct blocks are stored, with reuse across calls. The count is
\begin{align*}
 B&=4P(64,64)+4\cdot64+P(64,32)+P(32,64),\\
 P_{\mathrm{actor}}&=P(15,64)+P(26,64)+4B+P(14,24)+P(24,68)\\
 &\quad +P(192,64)+P(64,64)+P(68,64)+2P(64,1)=110{,}222.
\end{align*}
Changing only the task feature count from 24 to 26 adds $2\cdot64=128$. The checkpoint's architecture name is metadata. A staging packet carries $\vecb c_i$, $g_i(t)$, one geodesic ETA and one phase bit, hence $K_s+3$ scalar slots.

Count transmissions at the sender. A broadcast counts once regardless of recipient count. Assume at most one delivery per recipient per transmitted frame. Duplicating a request in transit could elicit more echoes without affecting the safety result. In this QF-CAS schedule the first grant schedules three OKs, and an accepted duplicate ACQUIRE sends one additional OK. A local decision also sends three dedicated site COMMIT unicasts independently of its robot COMMIT broadcasts. Hence the full upper count is $1+(k-1)+2+4+4+3=k+13$. A schedule that transmits both ACQUIREs before cancellation, delivers both to the site, and delivers all required votes and a timely OK can attain the full send count. A different timer policy may lower the attainable maximum. Charging the regular beacon to background traffic removes one incremental frame. Independent losses change deliveries, not the maximum number of scheduled transmissions. Repeated proposals, unrelated beacons, link-layer framing and retransmission outside the protocol have separate budgets. A frame count alone supplies no byte-size bound for a variable team roster. The task-site register itself occupies 16 bytes using one signed 32-bit holder, two unsigned 32-bit epoch/expiry fields, one byte for the commit bit and three padding bytes. This assumes no counter or timestamp reuse over the live epoch horizon.
\end{proof}
```

## Verification scope and reproduction

Run `python verify_theorems_ras.py` beside this document with SymPy installed. The script issues `theory_ras_verification_receipt.json` and records SHA-256 digests, software versions, per-result counts, and finite enumeration domains. It retains the baseline arithmetic and state exploration and adds independent checks for the RAS extensions. The all-traces safety result follows from the grant and local transition invariants above. Finite state exploration and symbolic checks exercise these invariants under the recorded assumptions. No mission results or trained weights enter this verification.
