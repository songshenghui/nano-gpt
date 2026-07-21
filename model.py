import torch
import torch.nn as nn
from torch.nn import functional as F
# 测试运行使用 可以在cpu上运行 loss 大约在 2.08
#learning_rate = 1e-4
#batch_size = 32
#block_size = 32
#eval_iters = 200
#max_iters = 5000
#eval_interval = 500
#dropout = 0
#n_embd = 32
#n_head = 4
#n_layer = 4


###参数大约在 25M, 训练需要的显存 7G, loss  
learning_rate = 3e-4
batch_size = 64
block_size = 256
eval_iters = 200
max_iters = 5000
eval_interval = 500
dropout = 0.2
n_embd = 512
n_head = 8
n_layer = 8
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#=============================
torch.manual_seed(1337)

with open('input.txt','r', encoding='utf-8') as f:
    text = f.read()


chars = sorted(list(set(text)))#看输入文本中有多少个 元素(包括各种符号) a,b,c,....
vocab_size = len(chars)

stoi = {ch:i for i, ch in enumerate(chars)}
itos = {i:ch for i, ch in enumerate(chars)}

encode = lambda s:[stoi[c] for c in s] #encode: 把字符串里的每个字符，转换成它对应的数字编号
decode = lambda l: ''.join([itos[i] for i in l])#decode: 把数字编号列表，重新转换回字符，再拼成一个字符串

data = torch.tensor(encode(text), dtype = torch.long)

n = int(0.9*len(data))
train_data = data[:n]
val_data = data[n:]


def get_batch(split):
    data = train_data if split =='train' else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    x, y = x.to(device), y.to(device)
    return x, y

@torch.no_grad
def estimate_loss():
    out = {}
    model.eval()
    for split in ['train','val']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y =get_batch(split)
            logits, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out

class Head(nn.Module):
    #自注意力
    def __init__(self, head_size):
        super().__init__()
        self.value = nn.Linear(n_embd, head_size, bias=False)
        self.query = nn.Linear(n_embd,head_size, bias=False)
        self.key = nn.Linear(n_embd, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(block_size,block_size)))#register_buffer：寄存器缓冲区。 tril 是下三角矩阵

        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        B, T, C = x.shape
        k = self.key(x) # B, T, C
        q = self.query(x) # B, T, C

        wei = q @ k.transpose(-2, -1) * C**-0.5 # (B, T, C) @ (B, C, T) -> (B, T, T)
        wei = wei.masked_fill(self.tril[:T, :T]==0, float('-inf'))#(B, T, T)
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)
        v = self.value(x)
        out = wei @ v

        return out
    

class MulitHeadAttention(nn.Module):
    #多头注意力
    def __init__(self,num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(n_embd, n_embd)#创建残差映射
        self.dropout = nn.Dropout(dropout)


    # 将多个注意力的信息 进行拼接
    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        out = self.dropout(self.proj(out))
        return out
    


class FeedFoward(nn.Module):
    #前反馈网络 由 FNN 组成
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.ReLU(),
            nn.Linear(4 * n_embd, n_embd),# 再映射回 n_embd，方便进行残差相加 
            nn.Dropout(dropout)
        )
    
    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    #负责将 多头注意力和 前馈网络进行 组合 形成 块
    def __init__(self, n_embd, n_head):
        super().__init__()
        head_size = n_embd//n_head
        self.sa = MulitHeadAttention(n_head,head_size)
        self.ffwd = FeedFoward(n_embd)
        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)
    
    def forward(self,x):
        #x = self.sa(x)
        #x = self.ffwd(x)
        #因为组合后网络变深 会使得模型参数更新困难所以添加 残差
        x = x + self.sa(self.ln1(x))

        x = x + self.ffwd(self.ln2(x))
        return x 


class BigramLanguageModel(nn.Module):
    def __init__(self,vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size,n_embd)
        self.position_embadding_table = nn.Embedding(block_size, n_embd)
        #self.sa_head = Head(n_embd)
        #self.sa_heads = MulitHeadAttention(4, n_embd//4)
        #self.ffwd = FeedFoward(n_embd)
        self.blocks = nn.Sequential(*[Block(n_embd, n_head) for _ in range(n_layer)])
        #self.blocks = nn.Sequential(
        #    Block(n_embd, n_head),
        #    Block(n_embd, n_head),
        #    Block(n_embd, n_head),
        #    Block(n_embd, n_head),)
        self.ln_f = nn.LayerNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size)


    def forward(self, idx, targets=None):
        B,T = idx.shape

        tok_embd = self.token_embedding_table(idx) #(B,T,C)
        pos_embd = self.position_embadding_table(torch.arange(T, device=device)) #(T,C)
        x = tok_embd + pos_embd
        #x = self.sa_head(x)
        #x = self.sa_heads(x)
        x = self.blocks(x)
        #x = self.ffwd(x)
        x = self.ln_f(x)
        logits = self.lm_head(x) #(B,T,vocab_size)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape
            logits = logits.view(B*T, C)
            targets = targets.view(B*T)
            loss = F.cross_entropy(logits,targets)
        return logits,loss
    
    def generate(self, idx, max_new_tokens):
        # 循环生成 max_new_tokens 个新的 token
        for _ in range(max_new_tokens):

            # 只保留最后 block_size 个 token，避免输入长度超过模型支持的最大上下文长度
            idx_cond = idx[:, -block_size:]

            # 将当前 token 序列输入模型，得到预测结果 logits 和损失 loss
            logits, loss = self(idx_cond)

            # 只取序列最后一个位置的预测结果
            # 因为我们要根据最后一个位置预测下一个 token
            # logits 形状从 (batch_size, sequence_length, vocab_size)
            # 变成 (batch_size, vocab_size)
            logits = logits[:, -1, :]

            # 使用 softmax 将 logits 转换为每个 token 的概率分布
            probs = F.softmax(logits, dim=-1)

            # 根据概率分布随机采样一个 token
            # num_samples=1 表示每个样本只选择一个新 token
            idx_next = torch.multinomial(probs, num_samples=1)

            # 将新生成的 token 拼接到原来的 token 序列末尾
            # dim=1 表示沿着序列长度方向拼接
            idx = torch.cat((idx, idx_next), dim=1)

        # 返回包含原始 token 和新生成 token 的完整序列
        return idx



model = BigramLanguageModel(vocab_size)
m = model.to(device)

#print parameters
print(sum(p.numel() for p in m.parameters())/1e6,"M")

optimzer = torch.optim.AdamW(model.parameters(),lr = learning_rate)


for iter in range(max_iters):

    if iter % eval_interval == 0:
        losses = estimate_loss()
        print(f"step{iter}: train_loss {losses['train']:.4f}, val_loss {losses['val']:.4f}")

        
    xb, yb = get_batch('train')
    logits, loss = model(xb,yb)
    optimzer.zero_grad(set_to_none=True)
    loss.backward()
    optimzer.step()



context = torch.zeros((1,1), dtype=torch.long, device=device)
print(decode(m.generate(context, max_new_tokens=300)[0].tolist())) 