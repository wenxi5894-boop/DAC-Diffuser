import torch
import torch.nn.functional as F
from torch.nn import Module, Parameter, ModuleList
import numpy as np
import torch.nn as nn
from .common import *
import pdb

class VarianceSchedule(Module):
#var_sched = VarianceSchedule(num_steps=100,beta_T=5e-2,mode='linear')
    def __init__(self, num_steps, mode='linear',beta_1=1e-4, beta_T=5e-2,cosine_s=8e-3):
        super().__init__()
        assert mode in ('linear', 'cosine')
        self.num_steps = num_steps
        self.beta_1 = beta_1
        self.beta_T = beta_T
        self.mode = mode

        if mode == 'linear':
            betas = torch.linspace(beta_1, beta_T, steps=num_steps)
        elif mode == 'cosine':
            timesteps = (
            torch.arange(num_steps + 1) / num_steps + cosine_s
            )
            alphas = timesteps / (1 + cosine_s) * math.pi / 2
            alphas = torch.cos(alphas).pow(2)
            alphas = alphas / alphas[0]
            betas = 1 - alphas[1:] / alphas[:-1]
            betas = betas.clamp(max=0.999)

        betas = torch.cat([torch.zeros([1]), betas], dim=0)     # Padding

        alphas = 1 - betas
        log_alphas = torch.log(alphas)
        for i in range(1, log_alphas.size(0)):  # 1 to T
            log_alphas[i] += log_alphas[i - 1]
        alpha_bars = log_alphas.exp()

        sigmas_flex = torch.sqrt(betas)
        sigmas_inflex = torch.zeros_like(sigmas_flex)
        for i in range(1, sigmas_flex.size(0)):
            sigmas_inflex[i] = ((1 - alpha_bars[i-1]) / (1 - alpha_bars[i])) * betas[i]
        sigmas_inflex = torch.sqrt(sigmas_inflex)

        self.register_buffer('betas', betas)
        self.register_buffer('alphas', alphas)
        self.register_buffer('alpha_bars', alpha_bars)
        self.register_buffer('sigmas_flex', sigmas_flex)
        self.register_buffer('sigmas_inflex', sigmas_inflex)

    def uniform_sample_t(self, batch_size):
        ts = np.random.choice(np.arange(1, self.num_steps+1), batch_size)
        return ts.tolist()
    def get_sigmas(self, t, flexibility):
        assert 0 <= flexibility and flexibility <= 1
        sigmas = self.sigmas_flex[t] * flexibility + self.sigmas_inflex[t] * (1 - flexibility)
        return sigmas #

class DiffusionTraj(Module):

    def __init__(self, net, var_sched:VarianceSchedule):
        super().__init__()
        # self.net(c0 * x_0 + c1 * e_rand, beta=beta, context=context)
        self.net = net  # TransformerConcatLinear net = self.diffnet(point_dim=4, context_dim=config.encoder_dim, tf_layer=config.tf_layer, residual=False)
        self.var_sched = var_sched #var_sched = VarianceSchedule(num_steps=100,beta_T=5e-2,mode='linear')

    #loss = self.diffusion.get_loss(y_t.cuda(), x_gph,encoded_age)
    def get_loss(self, x_0, context, encoded_age,encoded_env_data, t=None): #x_0是y_t 就是12时刻的一个未知的部分 torch.Size([256, 12, 2])
        batch_size, T ,point_dim = x_0.size()
        if t == None:
            t = self.var_sched.uniform_sample_t(batch_size)#随机选一个步长
        alpha_bar = self.var_sched.alpha_bars[t] #torch.Size([256])
        beta = self.var_sched.betas[t].cuda() #torch.Size([256])
        c0 = torch.sqrt(alpha_bar).view(-1, 1, 1).cuda()       # (B, 1, 1)
        c1 = torch.sqrt(1 - alpha_bar).view(-1, 1, 1).cuda()   # (B, 1, 1) torch.Size([256, 1, 1])
        e_rand = torch.randn_like(x_0).cuda()  # torch.Size([256, 4, 4])

        e_theta = self.net(c0 * x_0 + c1 * e_rand, beta=beta, context=context,
                           encoded_age = encoded_age,encoded_env_data=encoded_env_data)#torch.Size([256, 4, 4])

        # Wt = [1, 1, 1, 1, 1, 1, 1, 1]

        first_add = 1.3
        if (T == 4):
            Wt = [first_add, 1, 1, 1]
        elif (T == 3):
            Wt = [first_add, 1, 1]
        elif (T == 2):
            Wt = [first_add, 1]
        elif (T == 1):
            Wt = [first_add]

        loss = 0
        for i in range(e_theta.size(1)): #T
            loss_i = Wt[i]*F.mse_loss(e_theta[:,i,:].view(-1, point_dim), e_rand[:,i,:].view(-1, point_dim), reduction='mean')
            loss+=loss_i
        loss = loss/e_theta.size(1)

        return loss # 是sum? 区分时刻


    def sample(self, num_points, context,
               encoded_age,encoded_env_data,
               sample, bestof, point_dim=4, flexibility=0.0, ret_traj=False, sampling="ddpm", step=100):
        traj_list = []
        for i in range(sample): #采样次数/要生成的样本数？ sample=6
            batch_size = context.size(0) #个体的个数
            if bestof: #true
                x_T = torch.randn([batch_size, num_points, point_dim]).to(context.device) #从正态分布中得到的标准分布
            else:
                x_T = torch.zeros([batch_size, num_points, point_dim]).to(context.device)
            traj = {self.var_sched.num_steps: x_T} # x_T：torch.Size([3, 4, 2])
            stride = step
            #stride = int(100/stride)
            #traj[t]：【B，4，4】 单条轨迹迭代
            for t in range(self.var_sched.num_steps, 0, -stride):  #从self.var_sched.num_steps(100)到0 步长为step 100
                z = torch.randn_like(x_T) if t > 1 else torch.zeros_like(x_T)
                alpha = self.var_sched.alphas[t]
                alpha_bar = self.var_sched.alpha_bars[t]
                alpha_bar_next = self.var_sched.alpha_bars[t-stride]
                sigma = self.var_sched.get_sigmas(t, flexibility)
                c0 = 1.0 / torch.sqrt(alpha)
                c1 = (1 - alpha) / torch.sqrt(1 - alpha_bar)

                #traj中获取当前轨迹x_t
                x_t = traj[t]#torch.Size([3, 4, 2])#目标-预测轨迹 4个时刻的 两个值--4个值
                beta = self.var_sched.betas[[t]*batch_size]
                #将x_t，beta和context传递给net函数以获取输出e_theta
                # 这句？def forward(self, x, beta, context
                #                 , encoded_age
                e_theta = self.net(x_t, beta=beta, context=context
                                   ,encoded_age = encoded_age,encoded_env_data=encoded_env_data)  #torch.Size([B, 4, 4])
                # Save compact DSTCG routing statistics for visualization.
                
                if hasattr(self.net, "last_route_info"):
                    route_info = self.net.last_route_info
                    router = self.net.task_dynamic_router
                
                    # Condition order:
                    # context | age | trajectory | pressure | wind
                    traj_start = (
                        router.context_dim
                        + router.age_dim
                    )
                    traj_end = (
                        traj_start
                        + router.env_dims[0]
                    )
                
                    # Only the 32-D trajectory-condition slice is used
                    # by the following trajectory branch.
                    alpha = route_info[
                        "learned_alpha_traj"
                    ][:, traj_start:traj_end].detach()
                
                    shared_delta = route_info[
                        "traj_shared_delta"
                    ][:, traj_start:traj_end].detach()
                
                    specific_delta = route_info[
                        "traj_specific_delta"
                    ][:, traj_start:traj_end].detach()
                
                    shared_contribution = (
                        alpha * shared_delta
                    )
                
                    specific_contribution = (
                        (1.0 - alpha) * specific_delta
                    )
                
                    if not hasattr(self.net, "route_records"):
                        self.net.route_records = []
                
                    self.net.route_records.append({
                        "diffusion_step": int(t),
                
                        # [32]，每个轨迹条件维度的平均路由值
                        "alpha_dim": (
                            alpha.mean(dim=0)
                            .cpu()
                            .numpy()
                        ),
                
                        "alpha_mean": (
                            alpha.mean()
                            .cpu()
                            .item()
                        ),
                
                        "alpha_std": (
                            alpha.std(unbiased=False)
                            .cpu()
                            .item()
                        ),
                
                        "shared_norm": (
                            shared_contribution
                            .norm(dim=-1)
                            .mean()
                            .cpu()
                            .item()
                        ),
                
                        "specific_norm": (
                            specific_contribution
                            .norm(dim=-1)
                            .mean()
                            .cpu()
                            .item()
                        )
                    })
                if sampling == "ddpm":#true
                    #如果sampling为"ddpm"，使用DDPM采样方法计算下一个点x_next。 下一个点是什么意思
                    x_next = c0 * (x_t - c1 * e_theta) + sigma * z   #torch.Size([B, 4, 4])
                elif sampling == "ddim":
                    x0_t = (x_t - e_theta * (1 - alpha_bar).sqrt()) / alpha_bar.sqrt()
                    x_next = alpha_bar_next.sqrt() * x0_t + (1 - alpha_bar_next).sqrt() * e_theta
                else:
                    pdb.set_trace()
                #将生成的点x_next存储在traj中，供下一次迭代使用
                traj[t-stride] = x_next.detach()     # Stop gradient and save trajectory.
                #将上一个输出x_t移动到CPU内存
                traj[t] = traj[t].cpu()         # Move previous output to CPU memory.
                if not ret_traj:#果ret_traj为假，则删除时间步t处的中间轨迹
                   del traj[t]
            #为真，则将完整的轨迹traj附加到traj_list中。 中间过程吧？
            if ret_traj:
                traj_list.append(traj) #一条轨迹 迭代的过程
            else:#false
                traj_list.append(traj[0])#否则，只将最终生成的点traj[0]附加到traj_list中。 这边只有一条轨迹
        return torch.stack(traj_list) #【sample,B,4,4】

#####################   new code #######################


# class TaskAwareDynamicSharedSpecific(Module):
#     def __init__(self, point_dim=4, context_dim=256, age_dim=4,
#                  env_dims=(32, 32, 16), hidden_dim=256,
#                  residual_scale=0.03, vector_router=True):
#         super().__init__()
#         self.point_dim = point_dim
#         self.context_dim = context_dim
#         self.age_dim = age_dim
#         self.env_dims = tuple(env_dims)
#         self.env_total_dim = sum(self.env_dims)
#         self.condition_dim = context_dim + age_dim + self.env_total_dim
#         self.residual_scale = residual_scale
#         self.vector_router = vector_router

#         state_dim = 2 * point_dim
#         time_dim = 3
#         input_dim = self.condition_dim + state_dim + time_dim

#         self.encoder = nn.Sequential(
#             nn.Linear(input_dim, hidden_dim),
#             nn.LayerNorm(hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.LayerNorm(hidden_dim),
#             nn.SiLU()
#         )

#         self.shared_expert = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, self.condition_dim),
#             nn.Tanh()
#         )

#         self.traj_expert = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, self.condition_dim),
#             nn.Tanh()
#         )

#         self.pres_expert = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, self.condition_dim),
#             nn.Tanh()
#         )

#         self.wind_expert = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, self.condition_dim),
#             nn.Tanh()
#         )

#         router_out_dim = self.condition_dim if vector_router else 1

#         self.router_traj = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, router_out_dim),
#             nn.Sigmoid()
#         )
#         self.router_pres = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, router_out_dim),
#             nn.Sigmoid()
#         )
#         self.router_wind = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, router_out_dim),
#             nn.Sigmoid()
#         )

#         self.task_mix_traj = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, self.condition_dim),
#             nn.Tanh()
#         )
#         self.task_mix_pres = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, self.condition_dim),
#             nn.Tanh()
#         )
#         self.task_mix_wind = nn.Sequential(
#             nn.Linear(hidden_dim, hidden_dim),
#             nn.SiLU(),
#             nn.Linear(hidden_dim, self.condition_dim),
#             nn.Tanh()
#         )

#         nn.init.zeros_(self.shared_expert[-2].weight)
#         nn.init.zeros_(self.shared_expert[-2].bias)
#         nn.init.zeros_(self.traj_expert[-2].weight)
#         nn.init.zeros_(self.traj_expert[-2].bias)
#         nn.init.zeros_(self.pres_expert[-2].weight)
#         nn.init.zeros_(self.pres_expert[-2].bias)
#         nn.init.zeros_(self.wind_expert[-2].weight)
#         nn.init.zeros_(self.wind_expert[-2].bias)

#     def _pack_condition(self, context, encoded_age, encoded_env_data, x):
#         batch_size = x.size(0)

#         context = context.view(batch_size, -1)
#         encoded_age = encoded_age.view(batch_size, -1)

#         env_traj = encoded_env_data[0].to(x.device).view(batch_size, -1)
#         env_pres = encoded_env_data[1].to(x.device).view(batch_size, -1)
#         env_wind = encoded_env_data[2].to(x.device).view(batch_size, -1)

#         condition = torch.cat(
#             [context, encoded_age, env_traj, env_pres, env_wind],
#             dim=-1
#         )
#         return condition

#     def _split_condition(self, condition):
#         start = 0

#         context = condition[:, start:start + self.context_dim]
#         start += self.context_dim

#         encoded_age = condition[:, start:start + self.age_dim]
#         start += self.age_dim

#         env_traj = condition[:, start:start + self.env_dims[0]]
#         start += self.env_dims[0]

#         env_pres = condition[:, start:start + self.env_dims[1]]
#         start += self.env_dims[1]

#         env_wind = condition[:, start:start + self.env_dims[2]]

#         return context, encoded_age, [env_traj, env_pres, env_wind]

#     def _time_embedding(self, beta, batch_size):
#         beta = beta.view(batch_size, -1)[:, :1]
#         return torch.cat([beta, torch.sin(beta), torch.cos(beta)], dim=-1)

#     def _make_hidden(self, x, beta, context, encoded_age, encoded_env_data):
#         batch_size = x.size(0)
#         base_condition = self._pack_condition(context, encoded_age, encoded_env_data, x)
#         time_emb = self._time_embedding(beta, batch_size)
#         x_mean = x.mean(dim=1)
#         x_std = x.std(dim=1, unbiased=False)
#         h_input = torch.cat([base_condition, x_mean, x_std, time_emb], dim=-1)
#         h_k = self.encoder(h_input)
#         return base_condition, h_k, time_emb

#     def _route(self, expert_shared, expert_task, router_task, h_k):
#         alpha = router_task(h_k)
#         shared_delta = expert_shared(h_k)
#         task_delta = expert_task(h_k)
#         return alpha * shared_delta + (1.0 - alpha) * task_delta, alpha, shared_delta, task_delta

#     def forward(self, x, beta, context, encoded_age, encoded_env_data, return_info=False):
#         batch_size = x.size(0)
#         base_condition, h_k, time_emb = self._make_hidden(
#             x, beta, context, encoded_age, encoded_env_data
#         )

#         shared_delta = self.shared_expert(h_k)

#         traj_delta, alpha_traj, traj_shared_delta, traj_specific_delta = self._route(
#             self.shared_expert, self.traj_expert, self.router_traj, h_k
#         )
#         pres_delta, alpha_pres, pres_shared_delta, pres_specific_delta = self._route(
#             self.shared_expert, self.pres_expert, self.router_pres, h_k
#         )
#         wind_delta, alpha_wind, wind_shared_delta, wind_specific_delta = self._route(
#             self.shared_expert, self.wind_expert, self.router_wind, h_k
#         )

#         traj_mix = self.task_mix_traj(h_k)
#         pres_mix = self.task_mix_pres(h_k)
#         wind_mix = self.task_mix_wind(h_k)

#         traj_condition = base_condition + self.residual_scale * (traj_delta + traj_mix)
#         pres_condition = base_condition + self.residual_scale * (pres_delta + pres_mix)
#         wind_condition = base_condition + self.residual_scale * (wind_delta + wind_mix)

#         traj_context, traj_age, traj_env = self._split_condition(traj_condition)
#         pres_context, pres_age, pres_env = self._split_condition(pres_condition)
#         wind_context, wind_age, wind_env = self._split_condition(wind_condition)

#         outputs = {
#             "traj": (traj_context, traj_age, traj_env),
#             "pres": (pres_context, pres_age, pres_env),
#             "wind": (wind_context, wind_age, wind_env),
#         }

#         if not return_info:
#             return outputs

#         info = {
#             "alpha_traj": alpha_traj,
#             "alpha_pres": alpha_pres,
#             "alpha_wind": alpha_wind,
#             "shared_delta": shared_delta,
#             "traj_shared_delta": traj_shared_delta,
#             "traj_specific_delta": traj_specific_delta,
#             "pres_shared_delta": pres_shared_delta,
#             "pres_specific_delta": pres_specific_delta,
#             "wind_shared_delta": wind_shared_delta,
#             "wind_specific_delta": wind_specific_delta,
#         }
#         return outputs, info

#########################  路由实验  #####################
class TaskAwareDynamicSharedSpecific(Module):
    VALID_ROUTE_MODES = {
        "learned",
        "equal",
        "shared_only",
        "specific_only",
    }

    def __init__(
        self,
        point_dim=4,
        context_dim=256,
        age_dim=4,
        env_dims=(32, 32, 16),
        hidden_dim=256,
        residual_scale=0.03,
        vector_router=True
    ):
        super().__init__()

        self.point_dim = point_dim
        self.context_dim = context_dim
        self.age_dim = age_dim
        self.env_dims = tuple(env_dims)
        self.env_total_dim = sum(self.env_dims)
        self.condition_dim = (
            context_dim
            + age_dim
            + self.env_total_dim
        )

        self.residual_scale = residual_scale
        self.vector_router = vector_router

        # 推理阶段路由敏感性分析。
        # learned模式与原训练、测试行为完全一致。
        self.route_mode = "learned"

        state_dim = 2 * point_dim
        time_dim = 3
        input_dim = (
            self.condition_dim
            + state_dim
            + time_dim
        )

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU()
        )

        self.shared_expert = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.condition_dim),
            nn.Tanh()
        )

        self.traj_expert = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.condition_dim),
            nn.Tanh()
        )

        self.pres_expert = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.condition_dim),
            nn.Tanh()
        )

        self.wind_expert = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.condition_dim),
            nn.Tanh()
        )

        router_out_dim = (
            self.condition_dim
            if vector_router
            else 1
        )

        self.router_traj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, router_out_dim),
            nn.Sigmoid()
        )

        self.router_pres = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, router_out_dim),
            nn.Sigmoid()
        )

        self.router_wind = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, router_out_dim),
            nn.Sigmoid()
        )

        self.task_mix_traj = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.condition_dim),
            nn.Tanh()
        )

        self.task_mix_pres = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.condition_dim),
            nn.Tanh()
        )

        self.task_mix_wind = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.condition_dim),
            nn.Tanh()
        )

        # 初始时保持为原始条件，降低新增模块对训练初期的扰动。
        nn.init.zeros_(self.shared_expert[-2].weight)
        nn.init.zeros_(self.shared_expert[-2].bias)

        nn.init.zeros_(self.traj_expert[-2].weight)
        nn.init.zeros_(self.traj_expert[-2].bias)

        nn.init.zeros_(self.pres_expert[-2].weight)
        nn.init.zeros_(self.pres_expert[-2].bias)

        nn.init.zeros_(self.wind_expert[-2].weight)
        nn.init.zeros_(self.wind_expert[-2].bias)

    def set_route_mode(self, route_mode):
        """
        设置推理阶段的轨迹路由模式。

        learned:
            使用模型学习得到的动态路由权重。

        equal:
            共享专家和轨迹特定专家各占0.5。

        shared_only:
            只使用共享专家。

        specific_only:
            只使用轨迹特定专家。
        """
        if route_mode not in self.VALID_ROUTE_MODES:
            raise ValueError(
                f"Unsupported route mode: {route_mode}. "
                f"Expected one of "
                f"{sorted(self.VALID_ROUTE_MODES)}"
            )

        self.route_mode = route_mode

    def _pack_condition(
        self,
        context,
        encoded_age,
        encoded_env_data,
        x
    ):
        batch_size = x.size(0)

        context = context.view(batch_size, -1)
        encoded_age = encoded_age.view(
            batch_size,
            -1
        )

        env_traj = (
            encoded_env_data[0]
            .to(x.device)
            .view(batch_size, -1)
        )

        env_pres = (
            encoded_env_data[1]
            .to(x.device)
            .view(batch_size, -1)
        )

        env_wind = (
            encoded_env_data[2]
            .to(x.device)
            .view(batch_size, -1)
        )

        condition = torch.cat(
            [
                context,
                encoded_age,
                env_traj,
                env_pres,
                env_wind
            ],
            dim=-1
        )

        return condition

    def _split_condition(self, condition):
        start = 0

        context = condition[
            :,
            start:start + self.context_dim
        ]
        start += self.context_dim

        encoded_age = condition[
            :,
            start:start + self.age_dim
        ]
        start += self.age_dim

        env_traj = condition[
            :,
            start:start + self.env_dims[0]
        ]
        start += self.env_dims[0]

        env_pres = condition[
            :,
            start:start + self.env_dims[1]
        ]
        start += self.env_dims[1]

        env_wind = condition[
            :,
            start:start + self.env_dims[2]
        ]

        return (
            context,
            encoded_age,
            [env_traj, env_pres, env_wind]
        )

    def _time_embedding(
        self,
        beta,
        batch_size
    ):
        beta = beta.view(
            batch_size,
            -1
        )[:, :1]

        time_emb = torch.cat(
            [
                beta,
                torch.sin(beta),
                torch.cos(beta)
            ],
            dim=-1
        )

        return time_emb

    def _make_hidden(
        self,
        x,
        beta,
        context,
        encoded_age,
        encoded_env_data
    ):
        batch_size = x.size(0)

        base_condition = self._pack_condition(
            context,
            encoded_age,
            encoded_env_data,
            x
        )

        time_emb = self._time_embedding(
            beta,
            batch_size
        )

        # 当前带噪状态的统计描述。
        x_mean = x.mean(dim=1)
        x_std = x.std(
            dim=1,
            unbiased=False
        )

        h_input = torch.cat(
            [
                base_condition,
                x_mean,
                x_std,
                time_emb
            ],
            dim=-1
        )

        h_k = self.encoder(h_input)

        return (
            base_condition,
            h_k,
            time_emb
        )

    def _apply_route_mode(
        self,
        learned_alpha,
        route_mode
    ):
        """
        将学习得到的路由权重替换为指定的测试模式。
        """
        if route_mode == "learned":
            return learned_alpha

        if route_mode == "equal":
            return torch.full_like(
                learned_alpha,
                0.5
            )

        if route_mode == "shared_only":
            return torch.ones_like(
                learned_alpha
            )

        if route_mode == "specific_only":
            return torch.zeros_like(
                learned_alpha
            )

        raise ValueError(
            f"Unsupported route mode: {route_mode}"
        )

    def _route(
        self,
        expert_shared,
        expert_task,
        router_task,
        h_k,
        route_mode="learned"
    ):
        # 模型原本学习得到的路由权重。
        learned_alpha = router_task(h_k)

        # 根据测试模式得到实际使用的路由权重。
        alpha = self._apply_route_mode(
            learned_alpha,
            route_mode
        )

        shared_delta = expert_shared(h_k)
        task_delta = expert_task(h_k)

        routed_delta = (
            alpha * shared_delta
            + (1.0 - alpha) * task_delta
        )

        return (
            routed_delta,
            alpha,
            learned_alpha,
            shared_delta,
            task_delta
        )

    def forward(
        self,
        x,
        beta,
        context,
        encoded_age,
        encoded_env_data,
        return_info=False
    ):
        (
            base_condition,
            h_k,
            time_emb
        ) = self._make_hidden(
            x,
            beta,
            context,
            encoded_age,
            encoded_env_data
        )

        shared_delta = self.shared_expert(h_k)

        # 只有轨迹分支使用路由敏感性测试模式。
        (
            traj_delta,
            alpha_traj,
            learned_alpha_traj,
            traj_shared_delta,
            traj_specific_delta
        ) = self._route(
            self.shared_expert,
            self.traj_expert,
            self.router_traj,
            h_k,
            route_mode=self.route_mode
        )

        # 气压和风速保持训练时的学习路由，不参与本次敏感性测试。
        (
            pres_delta,
            alpha_pres,
            learned_alpha_pres,
            pres_shared_delta,
            pres_specific_delta
        ) = self._route(
            self.shared_expert,
            self.pres_expert,
            self.router_pres,
            h_k,
            route_mode="learned"
        )

        (
            wind_delta,
            alpha_wind,
            learned_alpha_wind,
            wind_shared_delta,
            wind_specific_delta
        ) = self._route(
            self.shared_expert,
            self.wind_expert,
            self.router_wind,
            h_k,
            route_mode="learned"
        )

        traj_mix = self.task_mix_traj(h_k)
        pres_mix = self.task_mix_pres(h_k)
        wind_mix = self.task_mix_wind(h_k)

        traj_condition = (
            base_condition
            + self.residual_scale
            * (traj_delta + traj_mix)
        )

        pres_condition = (
            base_condition
            + self.residual_scale
            * (pres_delta + pres_mix)
        )

        wind_condition = (
            base_condition
            + self.residual_scale
            * (wind_delta + wind_mix)
        )

        (
            traj_context,
            traj_age,
            traj_env
        ) = self._split_condition(
            traj_condition
        )

        (
            pres_context,
            pres_age,
            pres_env
        ) = self._split_condition(
            pres_condition
        )

        (
            wind_context,
            wind_age,
            wind_env
        ) = self._split_condition(
            wind_condition
        )

        outputs = {
            "traj": (
                traj_context,
                traj_age,
                traj_env
            ),
            "pres": (
                pres_context,
                pres_age,
                pres_env
            ),
            "wind": (
                wind_context,
                wind_age,
                wind_env
            )
        }

        if not return_info:
            return outputs

        # 实际路由后的贡献，用于后续绘制曲线。
        traj_shared_contribution = (
            alpha_traj
            * traj_shared_delta
        )

        traj_specific_contribution = (
            (1.0 - alpha_traj)
            * traj_specific_delta
        )

        info = {
            # 本次前向传播实际使用的轨迹路由权重。
            "alpha_traj": alpha_traj,

            # 模型原本学习得到的轨迹路由权重。
            "learned_alpha_traj": learned_alpha_traj,

            "alpha_pres": alpha_pres,
            "alpha_wind": alpha_wind,

            "learned_alpha_pres": learned_alpha_pres,
            "learned_alpha_wind": learned_alpha_wind,

            "shared_delta": shared_delta,

            "traj_shared_delta": traj_shared_delta,
            "traj_specific_delta": traj_specific_delta,

            "pres_shared_delta": pres_shared_delta,
            "pres_specific_delta": pres_specific_delta,

            "wind_shared_delta": wind_shared_delta,
            "wind_specific_delta": wind_specific_delta,

            "traj_shared_contribution": (
                traj_shared_contribution
            ),

            "traj_specific_contribution": (
                traj_specific_contribution
            ),

            "route_mode": self.route_mode,
            "time_embedding": time_emb
        }

        return outputs, info
####################################################################################

#有用代码
class TransformerConcatLinear(Module):
    def __init__(self, point_dim, context_dim, tf_layer, residual):
        super().__init__()
        ##########        new code        ################
        self.task_dynamic_router = TaskAwareDynamicSharedSpecific(
            point_dim=point_dim,
            context_dim=context_dim,
            age_dim=4,
            env_dims=(32, 32, 16),
            hidden_dim=context_dim,
            residual_scale=0.03,
            vector_router=True
        )
        #######################################################
        
        self.residual = residual # False
        self.pos_emb = PositionalEncoding(d_model=2*context_dim, dropout=0.1, max_len=24)
        self.concat1_2 = ConcatSquashLinear(context_dim, 2 * context_dim, context_dim + 3)
        self.layer = nn.TransformerEncoderLayer(d_model=2*context_dim, nhead=4, dim_feedforward=4*context_dim)
        self.transformer_encoder = nn.TransformerEncoder(self.layer, num_layers=tf_layer)
        self.concat3 = ConcatSquashLinear(2*context_dim,context_dim,context_dim+3)
        self.concat4 = ConcatSquashLinear(context_dim,context_dim//2,context_dim+3)
        self.linear = ConcatSquashLinear(context_dim//2, point_dim, context_dim+3)
        self.concat5 = ConcatSquashLinear(point_dim, point_dim, point_dim)
        self.linear_true = Linear(128, point_dim)

        self.concat_env_age_x_traj = ConcatSquashLinear(2, 128, 32)
        self.concat_env_age_x_inten = ConcatSquashLinear(1, 64, 36)
        self.concat_env_age_x_wind = ConcatSquashLinear(1, 64, 20)

        self.concat1 = ConcatSquashLinear(point_dim, 2 * context_dim,
                                          context_dim + 3)  # context_dim:384?  #ctx_emb:torch.Size([B, 1, 387]) x:torch.Size([B, 4, 4])
        #_type1
        # self.concat_env_age_x_traj_type1 = ConcatSquashLinear(2, 2, 32)
        # self.concat_env_age_x_inten_type1 = ConcatSquashLinear(1, 1, 36)
        # self.concat_env_age_x_wind_type1 = ConcatSquashLinear(1, 1, 20)  # x的输入维度,输出的维度，ctx的输入维度

        # self.concat1_type2 = ConcatSquashLinear(point_dim, 2 * context_dim, 347)
        # self.concat3_type2 = ConcatSquashLinear(2 * context_dim, context_dim, 347)
        # self.concat4_type2 = ConcatSquashLinear(context_dim, context_dim // 2, 347)
        # self.linear_type2 = ConcatSquashLinear(context_dim // 2, point_dim, 347)

        #=======================================================
        # Missing key(s) in state_dict: ,
        #========================================================
    # self.net(c0 * x_0 + c1 * e_rand, beta=beta, context=context,
    #                            encoded_age = encoded_age)

    def set_route_mode(self, route_mode):
        self.task_dynamic_router.set_route_mode(
            route_mode
        )
   #########   new code ######################
    def ptask_then_pshare(self, x, beta,
                      traj_context, traj_age, traj_env,
                      context, encoded_age, encoded_env_data):
        batch_size = x.size(0)
    
        beta = beta.view(batch_size, 1, 1)
        context = context.view(batch_size, 1, -1)
        traj_context = traj_context.view(batch_size, 1, -1)
    
        encoded_age = encoded_age.view(batch_size, 1, -1)
        traj_env = traj_env.to(x.device).view(batch_size, 1, -1)
    
        env_traj = traj_env
        env_inten = encoded_env_data[1].to(x.device).view(batch_size, 1, -1)
        env_wind = encoded_env_data[2].to(x.device).view(batch_size, 1, -1)
    
        x_traj = self.concat_env_age_x_traj(env_traj, x[:, :, 0:2])
        x_inten = self.concat_env_age_x_inten(torch.cat([env_inten, encoded_age], dim=-1), x[:, :, 2:3])
        x_wind = self.concat_env_age_x_wind(torch.cat([env_wind, encoded_age], dim=-1), x[:, :, 3:4])
    
        x = torch.cat((x_traj, x_inten, x_wind), dim=2)
    
        ctx_emb = torch.cat([beta, torch.sin(beta), torch.cos(beta), context], dim=-1)
    
        x = self.concat1_2(ctx_emb, x)
        final_emb = x.permute(1, 0, 2)
        final_emb = self.pos_emb(final_emb)
        trans = self.transformer_encoder(final_emb).permute(1, 0, 2)
        trans = self.concat3(ctx_emb, trans)
        trans = self.concat4(ctx_emb, trans)
        trans = self.linear(ctx_emb, trans)
    
        return trans
                        
   ######### old code #############################
    # def forward(self, x, beta, context
    #             , encoded_age,encoded_env_data
    #             ):
    #     trans = self.ptask_then_pshare(x, beta, context
    #             , encoded_age,encoded_env_data)
    #     return trans
################################################################


################  new code #####################################
    def forward(self, x, beta, context, encoded_age, encoded_env_data):
        conds, route_info = self.task_dynamic_router(
            x=x,
            beta=beta,
            context=context,
            encoded_age=encoded_age,
            encoded_env_data=encoded_env_data,
            return_info=True
        )
        self.last_route_info = route_info
    
        traj_context, traj_age, traj_envs = conds["traj"]
        traj_env = traj_envs[0]
    
        trans = self.ptask_then_pshare(
            x=x,
            beta=beta,
            traj_context=traj_context,
            traj_age=traj_age,
            traj_env=traj_env,
            context=context,
            encoded_age=encoded_age,
            encoded_env_data=encoded_env_data
        )
        return trans
                #1
            # return self.linear_true(trans)
