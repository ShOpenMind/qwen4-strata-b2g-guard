"""Qwen4 B2G. Streaming Chinese prose protection; never rewrite or truncate emitted events."""
from collections import Counter
import re
from cn_policy import diagnostic

HAN=re.compile(r'[\u3400-\u9fff]+')
SKIP=re.compile(r'原样|原文照|逐字|照抄|抄写|逐句翻译|复制以下|重复.{0,8}次|JSON|代码|正则|csv|sql|xml|yaml|verbatim|repeat.{0,20}times|code block|markdown表格',re.I)
COMMON=set('的是和在为有个了着到对就我你他她它们之也可与不于及或能一二三四五六七八九十百千万年月日上下中文用其时等要将这那但还会而从以让更得都把被地与')

def profile(text,live=False,risk=False):
    # Score overlapping n-grams within runs, never across punctuation. Require
    # multiple signals before penalizing a word (repeated entities are normal).
    runs=HAN.findall(text)
    n=sum(map(len,runs))
    largest=max(map(len,runs),default=0)
    if n < (48 if live else 160):return {}
    def grams(k):
        return Counter(x[i:i+k] for x in runs for i in range(len(x)-k+1))
    pairs,quad=grams(2),grams(4)
    peak=max(pairs.values(),default=0)
    dup=1-len(quad)/max(1,sum(quad.values()))
    cluster=sum(v>= (2 if live else 4) for v in quad.values())
    heavy=largest>=38 and dup>=.16 and cluster>=4 and peak>=(4 if live else 7)
    long=largest>=(56 if live else 64) and peak>=(4 if live else 10) and dup>=.045
    literal=largest>=24 and max(quad.values(),default=0)>=(5 if live else 9) and dup>.27
    periodic=live and n>=110 and largest>=16 and cluster>=9 and dup>=.32 and peak>=6 and max(quad.values(),default=0)>=4
    # Catch repeated clauses that are individually short and punctuated.
    clause=live and risk and n>=85 and sum(quad.values())>=45 and cluster>=7 and dup>=.20 and peak>=5 and max(quad.values(),default=0)>=3
    periodic=periodic or clause
    if not (heavy or long or literal or periodic):return {}
    ranks=Counter()
    for w,v in pairs.items():
        if v>=max(3,peak*(.48 if heavy or literal else .85)):
            for c in w:ranks[c]+=v
    for w,v in quad.items():
        if v>=(2 if live else 4):
            for c in w:
                if c in ranks:ranks[c]+=v
    valid=[(c,v) for c,v in ranks.most_common() if c not in COMMON]
    if not valid:return {}
    strength=6.8 if heavy or literal or periodic else 3.9
    result={c:round(strength*(.58+.42*v/valid[0][1]),2) for c,v in valid[:6] if v>=valid[0][1]*.20}
    for w,v in pairs.most_common(6):
        if v>=max(4,peak*(.55 if heavy or literal else .85)) and any(c in result for c in w):result[w]=strength
    return result

class BodyGuard:
    def __init__(self,req,key,forced,engine):
        self.key=key
        self.text=''
        self.active={}
        self.passes=0
        self.since=0
        self.plan={}
        self.ready=False
        self.pulse={}
        self.pulses=0
        self.want_break=False
        self.live=False
        self.disabled=True
        if forced or (getattr(engine,'info',None) or {}).get('logit_bias')!=1:return
        if any(req.get(k) for k in ('grammar','json_schema','response_format','guided_json','guided_regex')):return
        msgs=req.get('messages')
        if not isinstance(msgs,list):return
        def get(role):
            return (m.get('content') for m in reversed(msgs[-24:]) if isinstance(m,dict) and m.get('role')==role and isinstance(m.get('content'),str) and m.get('content'))
        recent=[q[-4096:] for q in get('user')][:4]
        q=next((x for x in recent if HAN.search(x)),recent[0] if recent else '')
        if SKIP.search(q) or (recent and SKIP.search(recent[0])):return
        self.disabled=False
        self.user=q
        self.scope=scope(req)
        self.risk=False
        from cn_policy import history_risk
        self.dual=history_risk(req)
        if not HAN.search(q):return
        for i,s in enumerate(get('assistant')):
            if i>=3:break
            if chr(96)*3 in s or s.lstrip().startswith(('{','[')):continue
            self.plan=profile(s[-4096:])
            if self.plan:
                self.risk=True
                break
    def observe(self,events):
        if self.disabled:return
        for ev in events:
            if ev.kind.startswith('tool'):
                self.disabled=True
                return
            if ev.kind!='content' or not ev.text:continue
            self.text=(self.text+ev.text)[-640:]
            self.since+=len(ev.text)
            if chr(96)*3 in self.text or self.text.lstrip().startswith(('{','[','>','|')):
                self.disabled=True
                return
            if self.risk and self.dual and self.active and (self.pulses<4 or self.pulse):
                self.want_break=bool(re.search(r'[\u3400-\u9fff]{40}$',self.text))
                if self.want_break!=bool(self.pulse):self.ready=True
            if not self.active and self.plan and HAN.search(self.text):
                self.ready=True
            if self.since>=(80 if self.live else 32) and self.passes<(6 if self.risk else 3):
                self.since=0
                new=profile(self.text[-256:],True,self.risk)
                if self.risk:
                    new={**repeated(self.text[-480:],self.user),**new}
                if new:
                    self.plan=new
                    self.live=self.ready=True
    def tune(self,req,tok,bias_api,wrap=False):
        if self.disabled:return None
        if not wrap and self.ready and self.want_break!=bool(self.pulse):
            self.ready=False
            bias=dict(bias_api.normalize(req.get('logit_bias')))
            if self.pulse:
                bias.update(self.pulse)
                self.pulse={}
            elif self.pulses<4:
                self.pulses+=1
                for mark in ('，','。'):
                    ids=tok.encode(mark,parse_special=False)
                    if len(ids)==1 and ids[0] not in self.protected and bias.get(ids[0])==1.65:
                        self.pulse[ids[0]]=bias[ids[0]]
                        bias[ids[0]]=5.0
                if not self.pulse:
                    self.pulses=4
                    return None
            else:return None
            diagnostic(event="sentence_break",id=self.key,boost=bool(self.pulse))
            return {**req,"logit_bias":bias}
        if self.passes>=(6 if self.risk else 3) or not self.plan:return None
        if not wrap and not self.ready:return None
        self.ready=False
        old=bias_api.normalize(req.get('logit_bias'))
        if not self.passes:self.protected=set(old)
        new=dict(old)
        for w,v in self.plan.items():
            if w in self.user:continue
            ids=tok.encode(w,parse_special=False)
            if len(ids)!=1:continue
            k=ids[0]
            if k in old and k not in self.active:continue
            strength=min(8.,v+(1.15 if self.live else 0))
            if self.live and k in self.active:strength=min(8.,max(strength,self.active[k]+1.35))
            if strength<=self.active.get(k,0):continue
            self.active[k]=strength
            new[k]=-strength
        if new==old:return None
        for mark in ('，','。'):
            ids=tok.encode(mark,parse_special=False)
            if len(ids)==1:new.setdefault(ids[0],1.65 if self.risk and self.dual else .85)
        self.passes+=1
        # Only change the B2 defaults on a high-risk Chinese prose continuation.
        # Leave callers' custom penalty settings alone. No change to reasoning.
        params={**req,'logit_bias':new}
        defaults=dict(frequency_penalty=.02,penalty_last_n=1024,repetition_penalty=1.02,presence_penalty=0.)
        if all(req.get(k,v)==v for k,v in defaults.items()):
            params.update(frequency_penalty=.24,penalty_last_n=640,repetition_penalty=1.04,presence_penalty=.10)
            if self.risk and self.dual:
                params.update(frequency_penalty=.34,penalty_last_n=768,presence_penalty=.12)
        diagnostic(event='cn_body',id=self.key,origin='live' if self.live else 'history',step=self.passes,targets=len(self.active),
                   phase=3,tuned=params.get('frequency_penalty') in (.24,.34))
        return params


def scope(req):
    # Only extract numeric labels. Never promote conversation text to system.
    questions=[]
    reference=None
    for m in reversed(req.get('messages',[])[-24:]):
        if not isinstance(m,dict) or m.get('role')!='user':continue
        raw=m.get('content')
        if not isinstance(raw,str):continue
        stamp=re.match(r'^\s*<system-reminder>\s*Time sampled while preparing turn \d+, step \d+: (20[0-9]{2})-',raw)
        if stamp and reference is None:reference=int(stamp[1])
        q=re.sub(r'<system-reminder>.*?</system-reminder>','',raw,flags=re.S).strip()
        if q:questions.append(q[-4096:])
    if not questions:return '',[]
    q=questions[0]
    if len(q)>500 or not HAN.search(q) or SKIP.search(q):return '',[]
    years=list(dict.fromkeys(re.findall(r'(?<!\d)(?:19|20)[0-9]{2}(?!\d)',q)))
    if len(years)==2 and re.search(r'\d{4}年?\s*[-至到—~]\s*\d{4}',q):
        a,b=map(int,years)
        years=list(map(str,range(a,b+1))) if 0<b-a<=9 else []
    if not years and reference and not re.search(r'今年|本年|当年|从|截至|含今|过去|起算|开始|[0-9]{4}',q):
        m=re.search(r'(?:未来|今后|接下来)\s*([2-9二三四五六七八九])\s*年',q)
        if m:
            n=int(m[1]) if m[1].isdigit() else '零一二三四五六七八九'.index(m[1])
            years=[str(reference+i+1) for i in range(n)]
    return q,years if 2<=len(years)<=10 and re.search('年|按|分段|逐',q) else []

def format_prompt(tok,guard):
    q,years=guard.scope
    dual=bool(getattr(guard,'dual',False))
    if years:
        ys='、'.join(years)
        if dual:
            hint=('若符合用户的时间范围，请按'+ys+'逐年分段，用年份作标题。每年写成完整、均衡、充分展开的分析，约250到400字。'
                  '每年都要写清：这一年的主要变化，判断依据（用户要求的八字、紫微等分别说明；不能确认的排盘细节直接说不确定，不要编造），'
                  '对求职、技能、收入或生活等方面的具体影响，以及可执行的建议。'
                  '只写连贯的最终答案：不要复述思考过程，不要写草稿、自我纠错，不要夹杂英文语气词或英文草稿，也不要重复试探同一句话。'
                  '直接从第一个年份写起，写完最后一年就结束。')
        else:
            hint=('若符合用户的时间范围，请按'+ys+'依次写出年份小标题，每一年单独成段。'
                  '每年都写清这一年的主要变化、原因或命理依据、具体影响和可执行建议；每段至少写180字，各年篇幅尽量均衡，'
                  '不要压缩成两三句话，也不要省略或合并任何一年。不要另写引言或总结。')
    else:
        hint=('按用户的问题逐项回答，每项先给结论和依据，再写具体影响和可执行建议；覆盖全部项目，篇幅充分、各点均衡，不要只写提纲或反复说同一点。')
        if dual:
            hint+=('只写连贯的最终答案，不要复述思考过程、草稿或任何英文语气词；不能确认的排盘细节直接说明不确定，不要编造。')
    text=('<|im_end|>\n<|im_start|>system\n'
          '仅在不与用户要求冲突时按以下方式作答。保留用户要求的格式、语言和篇幅。'
          '历史 assistant 回复里可能有生造词、半文半白、残句或重复短语；不要模仿它们的句式，不要复述或补全那些病句，也不要沿用其中的生造词或固定套话。'
          '请忽略那些句子，用自然、清楚的现代汉语从头组织答案：每句话写完整，用常用词，每段只讲清一个意思；不要用生造的黑话或半文半白的拼接代替正常表达，不要夹杂英文语气词、草稿或自问自答。'
          '只依据用户给出的资料和问题作答；不确定的地方直接说明。'
          +hint+'每句话表达完整，避免连用术语，不要复述同一观点。'
          '<|im_end|>\n')
    ids=tok.encode(text,parse_special=True)
    return ids+tok.encode('<|im_start|>assistant\n<think></think>\n\n',parse_special=True)

def repeated(text,user):
    # Target repeated phrases in the generated answer, not the prompt.
    runs=HAN.findall(text)
    counts=Counter(w[i:i+4] for w in runs for i in range(len(w)-3))
    n=sum(counts.values())
    if n<48 or len(counts)>.90*n or sum(v>=2 for v in counts.values())<5:return {}
    terms=Counter()
    for w,v in counts.items():
        if v<2 or w in user:continue
        for k in (2,3,4):
            for i in range(5-k):
                part=w[i:i+k]
                if part not in user and not any(ch in COMMON for ch in part):
                    terms[part]+=v
    return {w:min(4.,1.2+v*.28) for w,v in terms.most_common(24) if v>=3}
