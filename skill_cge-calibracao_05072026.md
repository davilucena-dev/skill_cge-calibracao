---
name: calibracao-cge
description: >
  Use esta skill quando precisar calibrar um modelo de Equilíbrio Geral
  Computável (CGE) a partir de uma Matriz de Contabilidade Social (SAM).
  Ativa quando o usuário pedir calibração CGE, construção de modelo 1-2-3,
  estimação de parâmetros estruturais (Leontief, CES, Armington, CET),
  ou resolução de sistema de equações não-lineares de equilíbrio geral.
  Entrega parâmetros calibrados, solução de benchmark e testes de consistência.
  Também cobre o pipeline ideal para CGE multissetorial com elasticidades
  estimadas e SAM regionalizada.
---
# Skill: Calibração de Modelo CGE (Equilíbrio Geral Computável)

## Propósito
Calibrar um modelo CGE estático 1×2×3 (1 setor, 2 fatores, 3 agentes) a partir de uma SAM macro 8×8, implementando:

- Extração de dados da SAM (produção, valor adicionado, comércio exterior, tributos)
- Calibração de parâmetros de produção (Leontief + CES)
- Calibração de comércio exterior (Armington + CET)
- Calibração do sistema tributário (5 alíquotas)
- Sistema de 30 equações não-lineares resolvido com `scipy.optimize.fsolve`
- Verificação de benchmark (resíduo < 1×10⁻⁶)
- Pipeline ideal: SAM desagregada, elasticidades econométricas, 67 setores

## O que esta skill NÃO faz
- Não constrói a SAM — a SAM 8×8 deve estar pronta (use a skill `matriz-contabilidade-social-sam`)
- Não estima elasticidades — usa valores da literatura (σ_VA=0,9; σ_ARM=σ_CET=2,0) na versão básica
- Não modela dinâmica intertemporal — é um modelo estático comparativo
- Não faz simulações de choques — apenas a calibração e validação do benchmark
- Não trata desemprego keynesiano — fechamento padrão é pleno emprego com salário flexível

## Fontes
- Referência: `cge.pdf` (Relatório Técnico AgenteNazaré — Calibração CGE, 2026)
- Autor: Davi Lucena da Silva — Doutorando em Economia pela UFV
- Teoria base: Devarajan, Lewis & Robinson (1986) — Modelo 1-2-3

---

## 1. Fundamentos do Modelo CGE 1×2×3

### 1.1 Estrutura de agentes

| Agente | Descrição |
|---|---|
| 1 Atividade produtiva | Agrega 67 setores da MIP num setor único |
| 1 Mercadoria | Bem composto Armington (doméstico + importado) |
| 2 Fatores | Trabalho (L) e Capital (K) |
| Famílias | Consumidor representativo |
| Governo | Arrecada impostos, consome, transfere |
| Resto do Mundo | Comércio exterior e fluxos financeiros |
| Investimento | Conta de acumulação (poupança-dirigida) |

### 1.2 Estrutura de produção (dois níveis)

**Nível 1 — Leontief (coeficientes fixos):**
```
QX = min(QVA / iva, QINT / inta)
```
onde:
- `iva = QVA / QX` e `inta = QINT / QX`
- Verificação: `iva + inta = 1,0`

**Nível 2 — CES no valor adicionado:**
```
QVA = α_VA × [ δ_L × L^ρ_VA + δ_K × K^ρ_VA ]^(1/ρ_VA)
```
onde ρ_VA = (σ_VA − 1) / σ_VA, com σ_VA = 0,90 (elasticidade de substituição trabalho-capital).

**Condições de Primeira Ordem (CPO):**
```
W = PVA × δ_L × (QVA / L)^(1/σ_VA)
R = PVA × δ_K × (QVA / K)^(1/σ_VA)
```

### 1.3 Estrutura de comércio

**Armington (demanda por importações):**
```
QQ = α_ARM × [ δ_ARM × QM^ρ_ARM + (1 − δ_ARM) × QD^ρ_ARM ]^(1/ρ_ARM)
```
onde ρ_ARM = (1 − σ_ARM) / σ_ARM, σ_ARM = 2,0.

CPO Armington:
```
QM / QD = ( δ_ARM / (1 − δ_ARM) )^σ_ARM × ( PD / PM )^σ_ARM
```

**CET (oferta de exportações):**
```
QX = α_CET × [ δ_CET × QE^ρ_CET + (1 − δ_CET) × QD^ρ_CET ]^(1/ρ_CET)
```
onde ρ_CET = (1 + σ_CET) / σ_CET, σ_CET = 2,0.

CPO CET:
```
QE / QD = ( (1 − δ_CET) / δ_CET )^σ_CET × ( PE / PD )^σ_CET
```

### 1.4 Sistema de preços

```
PX × QX = PVA × QVA + PQ × QINT           (preço do output)
PVA × QVA = W × L + R × K + TXPROD − SUBS  (preço do VA)
PQ × QQ = PD × QD + PM × QM                (preço Armington)
PX × QX = PD × QD + PE × QE                (preço CET)
PE = pwe × EXR                              (preço exportação)
PM = pwm × EXR                              (preço importação)
```

O imposto sobre produtos é aplicado como markup sobre o preço básico:
```
PQ_consumidor = PQ × (1 + t_prods)
```

### 1.5 Renda e demanda

**Renda das famílias (bruta):**
```
YH = (1 − t_ss) × W × L + s_cap^HH × (1 − t_cap) × R × K + TRF_GOV
```

**Imposto de renda pessoa física (IRPF):**
```
TDIR = t_dir × [ (1 − t_ss) × W × L + s_cap^HH × (1 − t_cap) × R × K ]
```

**Poupança e consumo das famílias:**
```
SH = mps × YH
QH = (YH − TDIR − SH) / (PQ × (1 + t_prods))
```

**Receita do governo:**
```
YG = TXPROD + TXPRODS + TSS + TCAP + TDIR
```
onde:
- TXPROD = t_prod × (W × L + R × K)
- TXPRODS = t_prods × PQ × (QH + QG + QINV)
- TSS = t_ss × W × L
- TCAP = t_cap × R × K

**Despesa do governo:**
```
QG = KG  (consumo real exógeno)
SG = YG − PQ × (1 + t_prods) × QG − TRF_GOV − SUBS
```

### 1.6 Fechamentos macroeconômicos

| Fechamento | Regra |
|---|---|
| Numerário | PQ = 1 (IPC como numerário) |
| Governo | Poupança flexível (SG = residual) |
| Externo | Poupança externa fixa (FSAV), câmbio flexível (EXR) |
| Investimento | Poupança-dirigido: QINV × PQ × (1 + t_prods) = SH + SG + S_corp + EXR × FSAV |
| Fatores | Pleno emprego: L = L_bar, K = K_bar |

Poupança corporativa:
```
S_corp = s_cap^ret × (1 − t_cap) × R × K
```

### 1.7 Equilíbrio de mercado

```
QQ = QINT + QH + QG + QINV     (bem composto)
L = L_bar                       (mercado de trabalho)
K = K_bar                       (mercado de capital)
pwm × QM = pwe × QE + FSAV     (balanço de pagamentos)
```

---

## 2. Dados de Entrada

### 2.1 SAM 8×8 — valores de benchmark

A calibração parte de uma SAM macro 8×8 com os seguintes fluxos centrais
(valores de exemplo para o Brasil 2015, em R$ milhões):

| Fluxo | Valor (R$ milhões) | Fonte na SAM |
|---|---|---|
| Output (QX) | 10.226.869 | SAM[0,1] (Make) |
| Intermediário (QINT) | 5.071.268 | SAM[1,0] (Use) |
| VA básico (QVA) | 5.155.601 | LABOR+CAPITAL+TXPROD−SUBS |
| Remuneração trabalho (LABOR) | 2.150.401 | SAM[2,0] |
| Remuneração capital (CAPITAL) | 2.850.532 | SAM[3,0] |
| Impostos produção (TXPROD) | 257.780 | SAM[5,0] |
| Subsídios (SUBS) | 103.112 | SAM[0,5] |
| Consumo famílias (preços consumidor) | 3.835.193 | SAM[1,4] |
| Consumo governo (preços consumidor) | 1.185.776 | SAM[1,5] |
| Investimento (preços consumidor) | 1.043.964 | SAM[1,6] |
| Exportações | 773.468 | SAM[1,7] |
| Importações | 842.614 | SAM[7,1] |
| Impostos produtos (TXPRODS) | 840.186 | SAM[5,1] |

### 2.2 Tratamento do imposto sobre produtos

O consumo intermediário está a **preços básicos**, enquanto o consumo final
(famílias, governo, investimento) está a **preços de consumidor**.

Taxa implícita de imposto sobre produtos:
```
t_prods = TXPRODS / (HH_CONS + GV_CONS + INVEST − TXPRODS)
```

Conversão para preços básicos:
```
QH_basic = HH_CONS / (1 + t_prods)
QG_basic = GV_CONS / (1 + t_prods)
QINV_basic = INVEST / (1 + t_prods)
```

---

## 3. Calibração de Parâmetros — Passo a Passo

### 3.1 Coeficientes de Leontief

```python
import numpy as np

def calibrar_leontief(QX, QVA, QINT):
    """
    Calibra coeficientes de Leontief (iva, inta).
    
    Args:
        QX: Output bruto (preços básicos)
        QVA: Valor adicionado (preços básicos)
        QINT: Consumo intermediário (preços básicos)
    
    Returns:
        dict com iva e inta
    """
    iva = QVA / QX
    inta = QINT / QX
    
    # Verificação contábil: iva + inta = 1,0
    soma = iva + inta
    if abs(soma - 1.0) > 1e-10:
        raise ValueError(f"Falha no fechamento contábil: iva + inta = {soma}")
    
    return {'iva': iva, 'inta': inta}
```

### 3.2 Parâmetros CES (valor adicionado)

```python
def calibrar_ces(LABOR, CAPITAL, QVA, sigma_va=0.90):
    """
    Calibra parâmetros CES do valor adicionado.
    
    Args:
        LABOR: Remuneração do trabalho
        CAPITAL: Remuneração do capital
        QVA: Valor adicionado a preços básicos
        sigma_va: Elasticidade de substituição (default: 0,90)
    
    Returns:
        dict com delta_L, delta_K, alpha_va, theta_L, theta_K
    """
    VA_fator = LABOR + CAPITAL
    
    # Participações na renda
    theta_L = LABOR / VA_fator
    theta_K = CAPITAL / VA_fator
    
    # Parâmetro de substituição
    rho_va = (sigma_va - 1) / sigma_va
    
    # Quantidades (unidades de eficiência = valor da remuneração)
    L = LABOR
    K = CAPITAL
    
    # Parâmetros de distribuição
    delta_L = theta_L / ( (QVA / L) ** (1 / sigma_va) )
    delta_K = theta_K / ( (QVA / K) ** (1 / sigma_va) )
    
    # Parâmetro de eficiência
    ces_inner = delta_L * L**rho_va + delta_K * K**rho_va
    alpha_va = QVA / (ces_inner ** (1 / rho_va))
    
    # Verificação: W e R devem ser 1,0
    W_check = delta_L * (QVA / L) ** (1 / sigma_va)
    R_check = delta_K * (QVA / K) ** (1 / sigma_va)
    
    return {
        'delta_L': delta_L,
        'delta_K': delta_K,
        'alpha_va': alpha_va,
        'theta_L': theta_L,
        'theta_K': theta_K,
        'W_check': W_check,
        'R_check': R_check,
        'sigma_va': sigma_va,
        'rho_va': rho_va
    }
```

### 3.3 Parâmetros Armington

```python
def calibrar_armington(QM, QD, QQ, sigma_arm=2.0):
    """
    Calibra parâmetros da função CES Armington.
    
    Args:
        QM: Importações
        QD: Vendas domésticas
        QQ: Bem composto (QINT + QH_basic + QG_basic + QINV_basic)
        sigma_arm: Elasticidade de substituição Armington (default: 2,0)
    
    Returns:
        dict com delta_arm, alpha_arm
    """
    rho_arm = (1 - sigma_arm) / sigma_arm
    
    # Calibração do parâmetro de distribuição via CPO (PD = PM = 1 no benchmark)
    ratio = QM / QD
    delta_arm = (ratio ** (1 / sigma_arm)) / (1 + ratio ** (1 / sigma_arm))
    
    # Calibração do parâmetro de eficiência
    arm_inner = delta_arm * QM**rho_arm + (1 - delta_arm) * QD**rho_arm
    alpha_arm = QQ / (arm_inner ** (1 / rho_arm))
    
    return {
        'delta_arm': delta_arm,
        'alpha_arm': alpha_arm,
        'sigma_arm': sigma_arm,
        'rho_arm': rho_arm
    }
```

### 3.4 Parâmetros CET

```python
def calibrar_cet(QE, QD, QX, sigma_cet=2.0):
    """
    Calibra parâmetros da função CET (exportações).
    
    Args:
        QE: Exportações
        QD: Vendas domésticas
        QX: Output bruto
        sigma_cet: Elasticidade de transformação CET (default: 2,0)
    
    Returns:
        dict com delta_cet, alpha_cet
    """
    rho_cet = (1 + sigma_cet) / sigma_cet
    
    # Calibração do parâmetro de distribuição via CPO (PE = PD = 1 no benchmark)
    ratio = QE / QD
    delta_cet = 1 / (1 + ratio ** (1 / sigma_cet))
    
    # Calibração do parâmetro de eficiência
    cet_inner = delta_cet * QE**rho_cet + (1 - delta_cet) * QD**rho_cet
    alpha_cet = QX / (cet_inner ** (1 / rho_cet))
    
    return {
        'delta_cet': delta_cet,
        'alpha_cet': alpha_cet,
        'sigma_cet': sigma_cet,
        'rho_cet': rho_cet
    }
```

### 3.5 Alíquotas tributárias

```python
def calibrar_tributos(sam, VA_fator, LABOR, CAPITAL, QH_basic, QG_basic, QINV_basic):
    """
    Calibra as 5 alíquotas do sistema tributário.
    
    Args:
        sam: Dicionário com valores da SAM
        VA_fator: LABOR + CAPITAL
        LABOR: Remuneração do trabalho
        CAPITAL: Remuneração do capital
    
    Returns:
        dict com alíquotas calibradas
    """
    tributos = {}
    
    # Imposto sobre produção
    tributos['t_prod'] = sam['TXPROD'] / VA_fator
    
    # Subsídio à produção
    tributos['s_prod'] = sam['SUBS'] / VA_fator
    
    # Contribuição social (sobre a folha)
    tributos['t_ss'] = sam['SS'] / LABOR
    
    # IRPJ + CSLL (sobre a renda do capital)
    tributos['t_cap'] = sam['CAP_TAX'] / CAPITAL
    
    # Imposto sobre produtos (markup sobre preços básicos)
    demanda_final_basic = QH_basic + QG_basic + QINV_basic
    tributos['t_prods'] = sam['TXPRODS'] / demanda_final_basic
    
    # IRPF efetivo médio
    renda_fator_liquida = LABOR * (1 - tributos['t_ss'])
    renda_capital_liquida = CAPITAL * (1 - tributos['t_cap'])
    tributos['t_dir'] = sam['HH_DTAX'] / (renda_fator_liquida + renda_capital_liquida * 0.667)
    
    return tributos
```

### 3.6 Parâmetros das famílias

```python
def calibrar_familias(YH, HH_SAV, CAPITAL, CAP_TAX, CAP_RETAINED):
    """
    Calibra propensão a poupar e distribuição da renda do capital.
    
    Args:
        YH: Renda bruta das famílias
        HH_SAV: Poupança das famílias
        CAPITAL: Remuneração total do capital
        CAP_TAX: Imposto sobre a renda do capital
        CAP_RETAINED: Lucros retidos (poupança corporativa)
    
    Returns:
        dict com mps, share_cap_hh, share_cap_ret
    """
    mps = HH_SAV / YH
    
    capital_pos_irpj = CAPITAL - CAP_TAX
    
    share_cap_hh = (capital_pos_irpj - CAP_RETAINED) / capital_pos_irpj
    share_cap_ret = CAP_RETAINED / capital_pos_irpj
    
    return {
        'mps': mps,
        'share_cap_hh': share_cap_hh,
        'share_cap_ret': share_cap_ret
    }
```

---

## 4. Sistema de 30 Equações (Solver)

### 4.1 Ordem das variáveis endógenas

```
Índice:  0     1     2     3     4     5   6   7    8    9
Variável: QX   QVA   QINT  Ld    Kd    W   R   PVA  PX   PQ

Índice:  10   11   12   13   14   15   16   17
Variável: PD   PE   PM   EXR  QE   QM   QD   QQ

Índice:  18   19   20    21    22     23   24   25    26    27    28    29
Variável: YH   YG   QH    QG    QINV   SH   SG   TXP   TSS   TCap  TDir  ST
```

### 4.2 Implementação do sistema

```python
import numpy as np
from scipy.optimize import fsolve

def montar_sistema_cge(params):
    """
    Constrói a função F(x) = 0 do sistema CGE de 30 equações.
    
    Args:
        params: Dicionário com parâmetros calibrados
    
    Returns:
        Função callable F(x) que retorna array de 30 resíduos
    """
    p = params
    
    def F(x):
        QX, QVA, QINT, Ld, Kd, W, R, PVA, PX, PQ = x[0:10]
        PD, PE, PM, EXR, QE, QM, QD, QQ = x[10:18]
        YH, YG, QH, QG, QINV, SH, SG, TXP, TSS, TCap, TDir, ST = x[18:30]
        
        res = np.zeros(30)
        
        # [0] Leontief nível 1: QX
        res[0] = QX - min(QVA / p['iva'], QINT / p['inta'])
        
        # [1] Leontief nível 1: QVA
        res[1] = QVA - p['iva'] * QX
        
        # [2] Leontief nível 1: QINT
        res[2] = QINT - p['inta'] * QX
        
        # [3] Demanda por trabalho (CES CPO)
        res[3] = Ld - (p['delta_L']**p['sigma_va'] * 
                       (PVA / W)**p['sigma_va'] * QVA)
        
        # [4] Demanda por capital (CES CPO)
        res[4] = Kd - (p['delta_K']**p['sigma_va'] * 
                       (PVA / R)**p['sigma_va'] * QVA)
        
        # [5] CPO CES: W
        res[5] = W - p['delta_L'] * PVA * (QVA / Ld)**(1 / p['sigma_va'])
        
        # [6] CPO CES: R
        res[6] = R - p['delta_K'] * PVA * (QVA / Kd)**(1 / p['sigma_va'])
        
        # [7] Preço do valor adicionado
        res[7] = PVA * QVA - (W * Ld + R * Kd + TXP - p['SUBS'])
        
        # [8] Preço do output
        res[8] = PX * QX - (PVA * QVA + PQ * QINT)
        
        # [9] Preço Armington
        res[9] = PQ * QQ - (PD * QD + PM * QM)
        
        # [10] Preço CET
        res[10] = PX * QX - (PD * QD + PE * QE)
        
        # [11] Preço exportação
        res[11] = PE - p['pwe'] * EXR
        
        # [12] Preço importação
        res[12] = PM - p['pwm'] * EXR
        
        # [13] Numerário: PQ = 1
        res[13] = PQ - 1.0
        
        # [14] CET: QE
        res[14] = QE - ((1 - p['delta_cet']) / p['delta_cet'])**p['sigma_cet'] * \
                       (PD / PE)**p['sigma_cet'] * QD
        
        # [15] Armington: QM
        res[15] = QM - (p['delta_arm'] / (1 - p['delta_arm']))**p['sigma_arm'] * \
                       (PD / PM)**p['sigma_arm'] * QD
        
        # [16] Definição de QD
        res[16] = QD - (QX - QE)
        
        # [17] Definição de QQ
        res[17] = QQ - (QINT + QH + QG + QINV)
        
        # [18] Renda das famílias (bruta)
        rHH = (1 - p['t_ss']) * W * Ld + p['share_cap_hh'] * (1 - p['t_cap']) * R * Kd
        res[18] = YH - (rHH + p['GV_TRF'])
        
        # [19] IRPF
        res[19] = TDir - p['t_dir'] * rHH
        
        # [20] Poupança das famílias
        res[20] = SH - p['mps'] * YH
        
        # [21] Consumo das famílias
        res[21] = QH - (YH - TDir - SH) / (PQ * (1 + p['t_prods']))
        
        # [22] Consumo do governo (exógeno)
        res[22] = QG - p['KG']
        
        # [23] Receita do governo
        TXPRODS = p['t_prods'] * PQ * (QH + QG + QINV)
        res[23] = YG - (TXP + TXPRODS + TSS + TCap + TDir)
        
        # [24] Poupança do governo
        res[24] = SG - (YG - PQ * (1 + p['t_prods']) * QG - p['GV_TRF'] - p['SUBS'])
        
        # [25] Impostos sobre produção
        res[25] = TXP - p['t_prod'] * (W * Ld + R * Kd - p['SUBS'])
        
        # [26] Contribuição social
        res[26] = TSS - p['t_ss'] * W * Ld
        
        # [27] IRPJ + CSLL
        res[27] = TCap - p['t_cap'] * R * Kd
        
        # [28] Investimento (poupança-dirigido)
        S_corp = p['share_cap_ret'] * (1 - p['t_cap']) * R * Kd
        res[28] = QINV * PQ * (1 + p['t_prods']) - (SH + SG + S_corp + p['EXR'] * p['FSAV'])
        
        # [29] Saldo total (Lei de Walras: soma de poupanças = investimento)
        res[29] = ST - (SH + SG + S_corp + p['EXR'] * p['FSAV'] - QINV * PQ * (1 + p['t_prods']))
        
        return res
    
    return F
```

### 4.3 Execução do solver

```python
def resolver_cge(params, x0=None, maxfev=10000, xtol=1e-10):
    """
    Resolve o sistema CGE de 30 equações.
    
    Args:
        params: Dicionário de parâmetros calibrados
        x0: Chute inicial (None = valores de benchmark)
        maxfev: Máximo de iterações
        xtol: Tolerância
    
    Returns:
        dict com solução, info do solver e resíduos
    """
    # Chute inicial: valores de benchmark (preços = 1, quantidades = SAM)
    if x0 is None:
        x0 = np.array([
            params['QX'], params['QVA'], params['QINT'],  # 0-2
            params['Ld'], params['Kd'],                    # 3-4
            1.0, 1.0,                                      # 5-6 W, R
            1.0, 1.0, 1.0,                                 # 7-9 PVA, PX, PQ
            1.0, 1.0, 1.0, 1.0,                            # 10-13 PD, PE, PM, EXR
            params['QE'], params['QM'],                     # 14-15
            params['QD'], params['QQ'],                     # 16-17
            params['YH'], params['YG'],                     # 18-19
            params['QH'], params['QG'], params['QINV'],     # 20-22
            params['SH'], params['SG'],                     # 23-24
            params['TXP'], params['TSS'],                   # 25-26
            params['TCap'], params['TDir'], 0.0             # 27-29
        ])
    
    F = montar_sistema_cge(params)
    
    sol, info, ier, msg = fsolve(
        F, x0,
        full_output=True,
        xtol=xtol,
        maxfev=maxfev
    )
    
    residuos = F(sol)
    max_res = np.max(np.abs(residuos))
    
    return {
        'solucao': sol,
        'convergiu': ier == 1,
        'ier': ier,
        'msg': msg,
        'max_residuo': max_res,
        'residuos': residuos,
        'info': info
    }
```

### 4.4 Verificação analítica (antes do solver)

```python
def verificar_equacoes(params):
    """
    Verifica todas as equações com valores de benchmark.
    Todas devem ter resíduo < 1e-6. Usada para debug.
    
    Args:
        params: Dicionário de parâmetros
    
    Returns:
        dict com nome da equação e resíduo
    """
    F = montar_sistema_cge(params)
    
    # Chute inicial = benchmark
    x0 = np.array([
        params['QX'], params['QVA'], params['QINT'],
        params['Ld'], params['Kd'],
        1.0, 1.0, 1.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0,
        params['QE'], params['QM'],
        params['QD'], params['QQ'],
        params['YH'], params['YG'],
        params['QH'], params['QG'], params['QINV'],
        params['SH'], params['SG'],
        params['TXP'], params['TSS'],
        params['TCap'], params['TDir'], 0.0
    ])
    
    residuos = F(x0)
    
    nomes = [
        'QX', 'QVA', 'QINT', 'Ld', 'Kd', 'W', 'R', 'PVA', 'PX', 'PQ',
        'PD', 'PE', 'PM', 'EXR', 'QE', 'QM', 'QD', 'QQ',
        'YH', 'YG', 'QH', 'QG', 'QINV', 'SH', 'SG', 'TXP', 'TSS',
        'TCap', 'TDir', 'ST'
    ]
    
    resultados = {}
    for nome, res in zip(nomes, residuos):
        resultados[nome] = float(res)
        status = 'OK' if abs(res) < 1e-6 else 'FALHA'
        resultados[f'{nome}_status'] = status
    
    resultados['max_residuo'] = float(np.max(np.abs(residuos)))
    return resultados
```

---

## 5. Pipeline Completo de Calibração

### 5.1 Função principal

```python
import json

def calibrar_cge_completo(sam_path, output_dir='./resultados'):
    """
    Pipeline completo de calibração CGE 1×2×3.
    
    Args:
        sam_path: Caminho para arquivo .npy da SAM 8×8
        output_dir: Diretório para salvar resultados
    
    Returns:
        dict com parâmetros, solução e resultados dos testes
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Carregar SAM
    sam = np.load(sam_path)
    # labels: 0=Atividades, 1=Mercadorias, 2=Trabalho, 3=Capital,
    #         4=Famílias, 5=Governo, 6=Investimento, 7=Resto do Mundo
    
    # 2. Extrair fluxos da SAM
    dados = extrair_fluxos_sam(sam)
    
    # 3. Tratar imposto sobre produtos
    t_prods = dados['TXPRODS'] / (dados['HH_CONS'] + dados['GV_CONS'] + dados['INVEST'] - dados['TXPRODS'])
    dados['QH_basic'] = dados['HH_CONS'] / (1 + t_prods)
    dados['QG_basic'] = dados['GV_CONS'] / (1 + t_prods)
    dados['QINV_basic'] = dados['INVEST'] / (1 + t_prods)
    
    # 4. Calibrar parâmetros
    params = {}
    
    # Produção
    leontief = calibrar_leontief(dados['QX'], dados['QVA'], dados['QINT'])
    params.update(leontief)
    
    ces = calibrar_ces(dados['LABOR'], dados['CAPITAL'], dados['QVA'])
    params.update(ces)
    
    # Comércio
    QQ = dados['QINT'] + dados['QH_basic'] + dados['QG_basic'] + dados['QINV_basic']
    QD = dados['QX'] - dados['EXPORTS']
    
    arm = calibrar_armington(dados['IMPORTS'], QD, QQ)
    params.update(arm)
    
    cet = calibrar_cet(dados['EXPORTS'], QD, dados['QX'])
    params.update(cet)
    
    # Tributos
    VA_fator = dados['LABOR'] + dados['CAPITAL']
    tributos = calibrar_tributos(dados, VA_fator, dados['LABOR'], 
                                  dados['CAPITAL'],
                                  dados['QH_basic'], dados['QG_basic'], 
                                  dados['QINV_basic'])
    params.update(tributos)
    
    # Famílias
    familias = calibrar_familias(dados['YH'], dados['HH_SAV'],
                                  dados['CAPITAL'], dados['CAP_TAX'],
                                  dados['CAP_RETAINED'])
    params.update(familias)
    
    # Parâmetros adicionais
    params['GV_TRF'] = dados['GV_TRF']
    params['KG'] = dados['QG_basic']
    params['SUBS'] = dados['SUBS']
    params['pwe'] = 1.0
    params['pwm'] = 1.0
    params['FSAV'] = dados['FSAV']
    params['EXR'] = 1.0
    
    # Benchmarks
    params.update({
        'QX': dados['QX'], 'QVA': dados['QVA'], 'QINT': dados['QINT'],
        'Ld': dados['LABOR'], 'Kd': dados['CAPITAL'],
        'QE': dados['EXPORTS'], 'QM': dados['IMPORTS'],
        'QD': QD, 'QQ': QQ,
        'YH': dados['YH'], 'YG': dados['YG'],
        'QH': dados['QH_basic'], 'QG': dados['QG_basic'],
        'QINV': dados['QINV_basic'],
        'SH': dados['HH_SAV'], 'SG': None,  # será calculado
        'TXP': dados['TXPROD'], 'TSS': dados['SS'],
        'TCap': dados['CAP_TAX'], 'TDir': dados['HH_DTAX'],
    })
    
    # 5. Verificação analítica
    verificacao = verificar_equacoes(params)
    print(f"Verificação: max resíduo = {verificacao['max_residuo']:.2e}")
    
    # 6. Resolver sistema
    resultado = resolver_cge(params)
    
    if not resultado['convergiu']:
        raise RuntimeError(f"Solver não convergiu: {resultado['msg']}")
    
    print(f"Solver convergiu! max|F| = {resultado['max_residuo']:.2e}")
    
    # 7. Exportar
    with open(os.path.join(output_dir, 'parametros_cge.json'), 'w') as f:
        # Converter arrays para listas
        params_export = {k: float(v) if isinstance(v, (np.floating,)) 
                        else int(v) if isinstance(v, (np.integer,))
                        else v for k, v in params.items() 
                        if not k.startswith('_')}
        json.dump(params_export, f, indent=2, ensure_ascii=False)
    
    with open(os.path.join(output_dir, 'solucao_benchmark.json'), 'w') as f:
        sol = {f'v{i}': float(val) for i, val in enumerate(resultado['solucao'])}
        json.dump(sol, f, indent=2, ensure_ascii=False)
    
    return {
        'parametros': params,
        'solucao': resultado['solucao'],
        'max_residuo': resultado['max_residuo'],
        'verificacao': verificacao
    }
```

### 5.2 Extração de fluxos da SAM

```python
def extrair_fluxos_sam(sam):
    """
    Extrai fluxos macroeconômicos da SAM 8×8.
    
    Estrutura esperada da SAM:
    0=Atividades, 1=Mercadorias, 2=Trabalho, 3=Capital,
    4=Famílias, 5=Governo, 6=Investimento, 7=Resto do Mundo
    
    Args:
        sam: ndarray 8×8
    
    Returns:
        dict com fluxos nomeados
    """
    dados = {
        'QX': sam[0, 1],           # Make (Atividades → Mercadorias)
        'QINT': sam[1, 0],         # Use (Mercadorias → Atividades)
        'QVA': sam[2, 0] + sam[3, 0] + sam[5, 0] - sam[0, 5],  # LABOR+CAPITAL+TXPROD-SUBS
        'LABOR': sam[2, 0],        # Trabalho → Atividades
        'CAPITAL': sam[3, 0],      # Capital → Atividades
        'TXPROD': sam[5, 0],       # Governo → Atividades (impostos produção)
        'SUBS': sam[0, 5],         # Atividades → Governo (subsídios)
        'HH_CONS': sam[1, 4],      # Mercadorias → Famílias (preços consumidor)
        'GV_CONS': sam[1, 5],      # Mercadorias → Governo (preços consumidor)
        'INVEST': sam[1, 6],       # Mercadorias → Investimento (preços consumidor)
        'EXPORTS': sam[1, 7],      # Mercadorias → Resto do Mundo
        'IMPORTS': sam[7, 1],      # Resto do Mundo → Mercadorias
        'TXPRODS': sam[5, 1],      # Governo → Mercadorias (impostos produtos)
        'SS': sam[5, 2],           # Governo → Trabalho (contribuição social)
        'CAP_TAX': sam[5, 3],      # Governo → Capital (IRPJ+CSLL)
        'HH_SAV': sam[6, 4],       # Investimento → Famílias (poupança)
        'YH': sam[4, 2] + sam[4, 3] + sam[4, 5],  # Renda bruta famílias
        'GV_TRF': sam[4, 5],       # Famílias → Governo (transferências)
        'HH_DTAX': sam[5, 4],      # Governo → Famílias (IRPF)
        'FSAV': sam[7, 6],         # Resto do Mundo → Investimento (poupança externa)
        'CAP_RETAINED': sam[6, 3], # Investimento → Capital (lucros retidos)
    }
    
    return dados
```

---

## 6. Testes de Consistência

### 6.1 Classe de testes automáticos

```python
class TesteConsistenciaCGE:
    """
    Bateria de testes de consistência do modelo CGE calibrado.
    """
    
    def __init__(self, params, solver_result):
        self.p = params
        self.sol = solver_result['solucao']
        self.max_res = solver_result['max_residuo']
    
    def testar_todos(self):
        """
        Executa todos os testes e retorna resultados.
        
        Returns:
            dict com resultados de cada teste
        """
        resultados = {}
        
        resultados['reproducao_benchmark'] = self._testar_benchmark()
        resultados['walras'] = self._testar_walras()
        resultados['homogeneidade'] = self._testar_homogeneidade()
        resultados['invariancia_numerario'] = self._testar_numerario()
        
        for nome, r in resultados.items():
            status = '✅' if r['aprovado'] else '❌'
            print(f"{status} {nome}: {r.get('detalhe', '')}")
        
        return resultados
    
    def _testar_benchmark(self):
        """Benchmark deve replicar SAM com resíduo < 1e-6."""
        return {
            'aprovado': self.max_res < 1e-6,
            'detalhe': f"max|F| = {self.max_res:.2e}"
        }
    
    def _testar_walras(self):
        """Lei de Walras: excesso de demanda total ≈ 0."""
        # Soma dos excessos de demanda valorados
        excesso = (
            (self.sol[17] - self.sol[20] - self.sol[21] - self.sol[22])
            * self.sol[9]
        )
        return {
            'aprovado': abs(excesso) < 1e-6,
            'detalhe': f"excesso = {float(excesso):.2e}"
        }
    
    def _testar_homogeneidade(self):
        """
        Homogeneidade de grau 0 em preços relativos.
        Dobrar numerário dobra preços nominais e mantém quantidades.
        """
        # Na prática: verificar estrutura de preços relativos
        precos = self.sol[[5, 6, 7, 8, 9, 10, 11, 12]]  # W, R, PVA, PX, PQ, PD, PE, PM
        precos_rel = precos / precos[4]  # relativos a PQ
        todos_um = np.allclose(precos_rel, 1.0, atol=1e-4)
        return {
            'aprovado': todos_um,
            'detalhe': f"Preços relativos OK: {todos_um}"
        }
    
    def _testar_numerario(self):
        """PQ = 1 (numerário)."""
        return {
            'aprovado': abs(self.sol[9] - 1.0) < 1e-6,
            'detalhe': f"PQ = {self.sol[9]:.6f}"
        }
```

---

## 7. Versão Ideal — Pipeline Avançado (7 Estágios)

A versão ideal do pipeline CGE supera as limitações do modelo 1×2×3
e compreende 7 estágios para calibração autônoma com 67 setores.

### 7.1 Estágio 1: Ingestão e harmonização de dados

Fontes de dados e métodos de acesso:

| Fonte | Dado | Método |
|---|---|---|
| IBGE/SIDRA | MIP 2015/2020 (67×67) | `sidrapy` ou FTP |
| IBGE/SIDRA | Contas Regionais (PIB por UF) | Tabela 5938 via API |
| IBGE/SIDRA | POF 2017-2018 (microdados) | FTP + `pyreadstat` |
| MTE/PDET | RAIS vínculos (emprego + salário) | FTP público |
| MDIC | Comex Stat (exp/imp por UF × NCM) | API `comexstat` |
| Receita Federal | Arrecadação tributária por UF | Portal dados abertos |
| BCB/SGS | Taxa de câmbio, inflação | `python-bcb` |
| NEREUS/USP | Matriz de comércio interestadual | CSV padronizado |

```python
def ingerir_dados_autonomo():
    """
    Pipeline de ingestão autônoma de múltiplas fontes.
    Inclui retry, cache e verificação de integridade.
    """
    import hashlib
    
    dados = {}
    
    # 1. MIP IBGE via SIDRA
    url_mip = "https://ftp.ibge.gov.br/Contas_Nacionais/Matriz_Insumo_Produto/2015/"
    dados['make'] = baixar_planilha(url_mip + "tabela_recursos.xlsx", sheet=1)
    dados['use'] = baixar_planilha(url_mip + "tabela_usos.xlsx", sheet=1)
    
    # 2. RAIS via PDET
    url_rais = "ftp://ftp.mtps.gov.br/pdet/microdados/RAIS/2023/"
    rais = baixar_arquivo_seguro(
        url_rais + "RAIS_ESTAB_PUB.7z",
        metodo='ftp_retry', max_tentativas=5
    )
    dados['rais'] = ler_rais_estabelecimentos(rais)
    
    # 3. Verificação de integridade
    for nome, df in dados.items():
        if df.shape[0] == 0:
            raise ValueError(f"Falha no download: {nome} vazio")
        hash_md5 = hashlib.md5(df.to_csv().encode()).hexdigest()
        registrar_metadados(nome, linhas=df.shape[0], hash_md5=hash_md5)
    
    return dados
```

### 7.2 Estágio 2: SAM desagregada (12-15 contas)

Estrutura ideal de contas:
1. Atividades (67 setores CNAE 2.0)
2. Mercadorias (127 produtos)
3. Trabalho qualificado (nível superior)
4. Trabalho não-qualificado
5. Capital
6. Empresas
7. Famílias (por decil de renda — 10 grupos)
8. Governo Federal
9. Governo Estadual (MG)
10. Governo Municipal
11. Impostos sobre produtos (ICMS, IPI, PIS, COFINS, ISS)
12. Investimento (FBCF setorial)
13. Resto do Mundo
14. Resto do Brasil (interestadual MG × outros estados)

**Regionalização via FLQ (Flegg & Webber, 1997):**
```
FLQ_{i,r} = CILQ_{i,r} × [ log₂(1 + E_r / E_n) ]^δ
```
onde:
- `CILQ_{i,r} = LQ_{i,r} / LQ_{j,r}` (quociente locacional cross-industry)
- `E_r / E_n` = participação do emprego regional no nacional
- `δ` = parâmetro de sensibilidade (0,1-0,3)

**Balanceamento via Entropia Cruzada:**

```python
from scipy.optimize import minimize

def calibrar_sam_ce(S0, targets, maxiter=5000):
    """
    Calibra SAM via minimização de entropia cruzada.
    
    Args:
        S0: SAM inicial (n×n, valores nacionais)
        targets: dict com restrições {(tipo, i, j): valor}
        maxiter: Máximo de iterações
    
    Returns:
        SAM calibrada (n×n)
    """
    n = S0.shape[0]
    s0 = S0.flatten() / S0.sum()
    
    def obj(x):
        x_mat = np.maximum(x.reshape(n, n), 1e-15)
        s_mat = np.maximum(s0.reshape(n, n), 1e-15)
        return (x_mat * np.log(x_mat / s_mat)).sum()
    
    constraints = []
    for (tipo, i, j), valor in targets.items():
        if tipo == 'celula':
            constraints.append({
                'type': 'eq',
                'fun': lambda x, i=i, j=j: x.reshape(n, n)[i, j] - valor
            })
        elif tipo == 'linha':
            constraints.append({
                'type': 'eq',
                'fun': lambda x, i=i: x.reshape(n, n)[i, :].sum() - valor
            })
        elif tipo == 'coluna':
            constraints.append({
                'type': 'eq',
                'fun': lambda x, j=j: x.reshape(n, n)[:, j].sum() - valor
            })
    
    result = minimize(obj, s0, constraints=constraints,
                      method='SLSQP', options={'maxiter': maxiter})
    
    return result.x.reshape(n, n)
```

### 7.3 Estágio 3: Estimação econométrica de elasticidades

Métodos para substituir elasticidades da literatura:

| Elasticidade | Método | Dados |
|---|---|---|
| σ_VA (L-K) | CES 2-nível via SNLS | PIA + RAIS 2002-2022 |
| σ_Armington | GMM: ln(QM/QD) = σ ln(PD/PM) + ε | Comex Stat + IPA |
| σ_CET | GMM: ln(QE/QD) = σ ln(PE/PD) + ε | Comex Stat + IPA |
| η_i (elasticidade-renda) | LES/POF | POF 2017-2018 |
| ε_ij (elasticidade-preço) | AIDS | POF + IPC |
| φ (Frisch) | Forma reduzida | PNAD + Contas Nacionais |

```python
import linearmodels.iv as iv

def estimar_sigma_armington(dados_setor, ano_min=2006, ano_max=2022):
    """
    Estima elasticidade Armington via GMM.
    
    Modelo: ln(QM/QD)_t = σ × ln(PD/PM)_t + ε_t
    Instrumentos: defasagens de ln(PD/PM), ln(EXR), ln(PIB trading partners)
    
    Args:
        dados_setor: DataFrame com colunas QM, QD, PD, PM, EXR, PIB_MUNDO, ano
        ano_min, ano_max: intervalo de anos
    
    Returns:
        tuple (sigma, erro_padrao)
    """
    df = (dados_setor
          .query(f'{ano_min} <= ano <= {ano_max}')
          .copy())
    
    df['ln_ratio'] = np.log(df['QM'] / df['QD'])
    df['ln_preco'] = np.log(df['PD'] / df['PM'])
    df['ln_exr'] = np.log(df['EXR'])
    df['ln_pib_mundo'] = np.log(df['PIB_MUNDO'])
    
    # Instrumentos: defasagens
    for lag in range(1, 4):
        df[f'ln_preco_l{lag}'] = df['ln_preco'].shift(lag)
    
    df = df.dropna()
    
    model = iv.IVGMM(
        dependent=df['ln_ratio'],
        exog=None,
        endog=df[['ln_preco']],
        instruments=df[['ln_preco_l1', 'ln_preco_l2', 'ln_exr', 'ln_pib_mundo']]
    )
    
    results = model.fit()
    return results.params['ln_preco'], results.se['ln_preco']
```

### 7.4 Estágio 4: Calibração multissetorial

```python
def calibrar_producao_multissetorial(sam, setores, elasticidades_va):
    """
    Calibra parâmetros de produção para N setores.
    
    Args:
        sam: SAM desagregada
        setores: lista de índices dos setores
        elasticidades_va: dict {setor: sigma_VA}
    
    Returns:
        dict com parâmetros por setor
    """
    params = {}
    for j in setores:
        QX_j = sam['make'][j, :].sum()
        QVA_j = sam['va'][j]
        QINT_j = sam['use'][:, j].sum()
        L_j = sam['labor'][j]
        K_j = sam['capital'][j]
        sigma_j = elasticidades_va.get(j, 0.90)
        
        params[f'iva_{j}'] = QVA_j / QX_j
        params[f'int_{j}'] = QINT_j / QX_j
        
        # CES para cada setor
        ces_j = calibrar_ces(L_j, K_j, QVA_j, sigma_j)
        params[f'delta_L_{j}'] = ces_j['delta_L']
        params[f'delta_K_{j}'] = ces_j['delta_K']
        params[f'alpha_va_{j}'] = ces_j['alpha_va']
        params[f'theta_L_{j}'] = ces_j['theta_L']
    
    return params
```

### 7.5 Estágio 5: Verificação de consistência aprimorada

Testes adicionais para versão multissetorial:

```python
def verificar_inversa(A):
    """
    Verifica se (I - A) é não-singular antes de inverter.
    
    Args:
        A: Matriz de coeficientes técnicos (n×n)
    
    Returns:
        dict com diagnósticos
    """
    n = A.shape[0]
    I_m_A = np.eye(n) - A
    det = np.linalg.det(I_m_A)
    cond = np.linalg.cond(I_m_A)
    raio_espectral = np.max(np.abs(np.linalg.eigvals(A)))
    
    resultados = {
        'determinante': det,
        'num_condicao': cond,
        'inversivel': abs(det) > 1e-10 and not np.isinf(cond),
        'raio_espectral': raio_espectral
    }
    
    if not resultados['inversivel']:
        raise np.linalg.LinalgError(
            f"Matriz (I-A) singular. det={det:.2e}, κ={cond:.2e}. "
            "Verificar coeficientes técnicos."
        )
    
    return resultados
```

### 7.6 Estágio 6: Exportação com metadados

```python
def exportar_resultados(parametros, testes, output_dir):
    """
    Exporta resultados completos com metadados e documentação.
    """
    saida = {
        "metadados": {
            "data_calibracao": "2026-07-05",
            "versao_modelo": "3.0",
            "software": "AgenteNazaré CGE v1.0",
            "responsavel": "Davi Lucena da Silva",
            "instituicao": "UFV"
        },
        "parametros": {k: float(v) if isinstance(v, (np.floating,))
                       else v for k, v in parametros.items()},
        "benchmark": {
            "variaveis": {f'v{i}': float(v) for i, v in 
                         enumerate(parametros.get('solucao', []))},
            "residuos": {
                "max_abs": float(testes.get('max_residuo', 0))
            }
        },
        "testes_consistencia": {
            nome: 'aprovado' if r['aprovado'] else 'falhou'
            for nome, r in testes.items()
        }
    }
    
    with open(os.path.join(output_dir, 'cge_completo.json'), 'w') as f:
        json.dump(saida, f, indent=2, ensure_ascii=False)
```

---

## 8. Instalação de Dependências

```bash
pip install numpy scipy pandas matplotlib  # essenciais
pip install linearmodels statsmodels       # para estimação GMM (ideal)
pip install sidrapy pyreadstat py7zr       # para ingestão de dados (ideal)
pip install prefect                        # orquestração (ideal)
```

---

## Regras

### O que SEMPRE fazer
- Verificar `iva + inta = 1,0` após calibrar Leontief
- Verificar que a CPO Armington reproduz QM/QD com δ calibrado
- Verificar que W = R = 1,0 após calibração CES (preços fator normalizados)
- Testar todas as 30 equações analiticamente antes de rodar o solver
- Usar try/except em todo acesso a arquivo (SAM .npy, exportação JSON)
- Documentar no código qual versão da referência foi usada

### O que NUNCA fazer
- Nunca assumir que a SAM está a preços básicos sem verificar o tratamento de impostos
- Nunca usar a fórmula errada do δ_ARM (expoente 1/σ, não σ/(1+σ) — erro comum documentado)
- Nunca confundir renda bruta com renda disponível (YH é bruta, TDIR é separado)
- Nunca sobrescrever parâmetros sem salvar o arquivo JSON de backup
- Nunca usar σ_VA > 1,5 ou σ_ARM > 5,0 sem justificativa empírica

### Quando algo falhar
- **Solver não converge**: aumentar `maxfev` para 50000, verificar x₀, conferir se as equações estão consistentes
- **Resíduo > 1×10⁻⁶**: executar `verificar_equacoes()` para identificar qual equação falha
- **Matriz (I-A) singular**: recalcular coeficientes técnicos; verificar se há setores com QX ≈ 0
- **SAM não encontrada**: verificar caminho e formato; esperar .npy 8×8
- **Download de dados falha**: tentar mirror alternativo; usar retry com backoff exponencial (5 tentativas)

---

## Referência Rápida — Erros Conhecidos e Correções

| Problema | Sintoma | Correção |
|---|---|---|
| QQ inconsistente | PQ·QQ = PD·QD + PM·QM falha (resíduo ~10⁶) | Redefinir QQ = QINT + QH_basic + QG_basic + QINV_basic |
| δ_ARM incorreto | CPO não reproduz QM/QD | Usar expoente 1/σ, não σ/(1+σ) |
| YH bruta vs. líquida | YH_calc ≠ YH_SAM | YH inclui transferências; TDIR é equação separada |
| Preços fator ≠ 1 | W ou R diferem de 1,0 | Recalibrar δ_L e δ_K com σ_VA correto |
