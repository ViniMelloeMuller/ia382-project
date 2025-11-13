import os
import asyncio
from pathlib import Path
from typing import Dict, Any, Optional, List

import pandas as pd
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

from src.models import EvaluationMetrics

load_dotenv()

def _load_judge_template(template_path: Path) -> str:
    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()


def _build_chain(judge_llm: ChatGoogleGenerativeAI, template: str):
    """Create a LangChain runnable from the file template and LLM with structured output."""
    prompt = ChatPromptTemplate.from_template(template)
    # judge_llm is already configured with structured output
    return prompt | judge_llm


async def _evaluate_single(
    chain,
    model_output: str,
    seminar_title: str,
    seminar_abstract: str,
    bio_of_the_speaker: str,
    seminar_transcription: str,
) -> Optional[Dict[str, Any]]:
    try:
        result = await chain.ainvoke(
            {
                "model_output": model_output or "",
                "seminar_title": seminar_title or "",
                "seminar_abstract": seminar_abstract or "",
                "bio_of_the_speaker": bio_of_the_speaker or "",
                "seminar_transcription": seminar_transcription or ""
            }
        )
        # When using with_structured_output(EvaluationMetrics), result is a Pydantic model
        if isinstance(result, EvaluationMetrics):
            return result.model_dump()
        if isinstance(result, dict):
            return result
        # Fallback: try getattr for pydantic-like objects
        return {k: getattr(result, k) for k in EvaluationMetrics.model_fields.keys()}
    except Exception as e:
        return {"judge_error": str(e)}


async def get_results(
    reference_file: Path,
    output_file: Optional[Path] = None,
    sheet_name: str = "Answers",
    judge_prompt_path: Path = Path("src/judge_prompt.md"),
    concurrency: int = 8,
) -> Path:
    """Avalia respostas usando o LLM julgador e escreve nova planilha com métricas.

    Args:
        reference_file: caminho do arquivo xlsx de referência (colunas esperadas: [model_name, response]).
        output_file: caminho do arquivo de saída; por padrão, cria <nome>_judged.xlsx ao lado do original.
        sheet_name: nome da planilha com as respostas (default: "Answers").
        judge_prompt_path: caminho do arquivo de prompt do juiz.
        concurrency: limite de concorrência para chamadas ao LLM.

    Returns:
        Path: caminho do arquivo Excel gerado com as colunas de métricas adicionadas.
    """
    # Preparação
    template = _load_judge_template(judge_prompt_path)
    api_key = os.getenv("GOOGLE_GENAI_API_KEY")
    if not api_key:
        raise RuntimeError("GOOGLE_GENAI_API_KEY não definido no ambiente.")

    judge_llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-pro",
        api_key=api_key,
        temperature=0,
        max_tokens=None,
        timeout=None,
        max_retries=5,
    ).with_structured_output(EvaluationMetrics)
    
    chain = _build_chain(judge_llm, template)

    # Lê todas as abas para preservar conteúdo ao escrever a cópia
    all_sheets: Dict[str, pd.DataFrame] = pd.read_excel(
        reference_file, engine="openpyxl", sheet_name=None
    )
    if sheet_name not in all_sheets:
        raise ValueError(f"A planilha '{sheet_name}' não foi encontrada no arquivo.")

    df = all_sheets[sheet_name].copy()

    # Descobrir campos auxiliares (seminar_title, seminar_abstract) se existirem
    # Tenta: (1) colunas na própria aba Answers; (2) aba 'Metadata'; (3) vazios
    seminar_title = ""
    seminar_abstract = ""
    if {"seminar_title", "seminar_abstract"}.issubset(df.columns):
        seminar_title = str(df["seminar_title"].iloc[0])
        seminar_abstract = str(df["seminar_abstract"].iloc[0])
        bio_of_the_speaker = str(df["bio_of_the_speaker"].iloc[0])
        seminar_transcription = str(df["seminar_transcription"].iloc[0])
    elif "Metadata" in all_sheets:
        meta = all_sheets["Metadata"]
        # Suporta formato chave-valor ou colunas dedicadas
        if {"seminar_title", "seminar_abstract"}.issubset(meta.columns):
            seminar_title = str(meta["seminar_title"].iloc[0])
            seminar_abstract = str(meta["seminar_abstract"].iloc[0])
            bio_of_the_speaker = str(meta["bio_of_the_speaker"].iloc[0])
            seminar_transcription = str(meta["seminar_transcription"].iloc[0])
        elif {"key", "value"}.issubset(meta.columns):
            md = (
                meta.set_index("key")["value"].astype(str).to_dict()  # type: ignore[index]
            )
            seminar_title = md.get("seminar_title", "")
            seminar_abstract = md.get("seminar_abstract", "")
            bio_of_the_speaker = md.get("bio_of_the_speaker", "")
            seminar_transcription = md.get("seminar_transcription", "")

    # Verificações de colunas mínimas
    required_cols = ["model_name", "response"]
    for col in required_cols:
        if col not in df.columns:
            raise ValueError(
                f"Coluna obrigatória ausente em '{sheet_name}': '{col}'. Presentes: {list(df.columns)}"
            )

    # Configuração de concorrência
    sem = asyncio.Semaphore(concurrency)

    async def _task(row_idx: int, text: str):
        async with sem:
            return row_idx, await _evaluate_single(
                chain, text, seminar_title, seminar_abstract, bio_of_the_speaker, seminar_transcription
            )

    # Dispara avaliações para todas as linhas com resposta
    tasks: List[asyncio.Task] = []
    for i, row in df.iterrows():
        text = str(row.get("response", "") or "")
        if text.strip():
            tasks.append(asyncio.create_task(_task(i, text)))

    results_cols: Dict[str, List[Any]] = {}

    if tasks:
        for coro in asyncio.as_completed(tasks):
            row_idx, res = await coro
            if res is None:
                res = {"judge_error": "no_result"}
            # Normaliza campos para colunas
            for key in [
                "theoretical_foundation",
                "comprehension",
                "coherence",
                "analytical_depth",
                "qualitative_justification",
                "judge_error",
            ]:
                # Garante lista com tamanho do DF
                if key not in results_cols:
                    results_cols[key] = [None] * len(df)
                results_cols[key][row_idx] = res.get(key) if isinstance(res, dict) else None

    # Anexa colunas ao DataFrame principal
    for k, v in results_cols.items():
        df[k] = v

    # Atualiza a coleção de abas e escreve uma cópia
    all_sheets[sheet_name] = df
    if output_file is None:
        output_file = reference_file.with_stem(reference_file.stem + "_judged")

    with pd.ExcelWriter(output_file, engine="openpyxl") as writer:
        for name, sdf in all_sheets.items():
            sdf.to_excel(writer, sheet_name=name, index=False)

    return output_file


async def main(
    reference_path: Optional[str] = None,
    output_path: Optional[str] = None,
) -> None:
    """Ponto de entrada: executa avaliação e grava a planilha cópia com resultados."""
    if reference_path is None:
        # Permite usar variável de ambiente ou fallback padrão
        reference_path = os.getenv("REFERENCE_XLSX", "data/reference.xlsx")

    out = await get_results(Path(reference_path), Path(output_path) if output_path else None)
    print(f"Arquivo gerado: {out}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Avalia respostas com LLM julgador e escreve planilha.")
    parser.add_argument("--reference", dest="reference", type=str, default=None, help="Caminho da planilha de referência (.xlsx)")
    parser.add_argument("--output", dest="output", type=str, default=None, help="Caminho do arquivo de saída (.xlsx)")
    args = parser.parse_args()

    asyncio.run(main(args.reference, args.output))


