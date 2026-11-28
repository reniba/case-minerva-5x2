# Case Indústria Minerva Foods: 7.200 cabeças por semana na escala 5x2

Modelo de apoio ao case do Summer Job Minerva Foods 2026/2027. Ele calcula como uma linha de abate pode manter 7.200 cabeças por semana passando de seis para cinco dias de operação.

## O que o script faz

1. **Tabela de cenários:** horas de linha por dia necessárias para 1.440 cabeças, para cada combinação de ritmo e OEE.
2. **Programação linear:** encontra o menor número de horas de linha além dos dois turnos de 8 h, respeitando higienização (4 h por dia), manutenção (24 h por semana) e capacidade da câmara de resfriamento (2.500 carcaças). Inclui análise de sensibilidade de OEE e ritmo.
3. **Simulação da câmara:** acompanha a ocupação em passos de 15 minutos, com permanência mínima de 24 h e saída em ordem de entrada, e mede quanto descompasso entre abate e desossa a câmara tolera.

## Como rodar

```bash
pip install numpy scipy
python modelo_abate_5x2.py
```

O script imprime os resultados no terminal e salva a série horária da câmara em `camara_series.csv`.

## Principais resultados

| Cenário | Cabeças por hora | Horas de linha por dia | Horas além dos turnos por semana |
| --- | --- | --- | --- |
| Proposta: ritmo +3%, OEE 88% | 80,0 | 18,0 | 10,0 |
| Evolução: ritmo +5%, OEE 90% | 83,4 | 17,3 | 6,4 |

Na proposta, a câmara tem pico de 1.440 carcaças com a desossa sincronizada e tolera até 13 horas de descompasso entre abate e desossa.

## Premissas

- 75 cabeças por hora programada é a média realizada hoje, com OEE de 85% embutido.
- Dois turnos de 8 h cobrem 16 h de linha por dia sem hora extra.
- O custo é medido em horas de linha, porque o case não informa salários.

O modelo é determinístico e não representa a relação entre ritmo e quebras, que o case não quantifica.

Autor: Renan Correia Monteiro Soares, Engenharia de Computação, USP São Carlos.
