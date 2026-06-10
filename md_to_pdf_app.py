from __future__ import annotations

from pathlib import Path

import streamlit as st

from markdown_pdf import markdown_to_pdf_bytes


ROOT = Path(__file__).resolve().parent
EXPORT_DIR = ROOT / "outputs" / "pdf_exports"
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def list_markdown_files() -> list[Path]:
    files = []
    for path in ROOT.rglob("*.md"):
        if ".venv" in path.parts or "outputs" in path.parts and path.parent.name == "pdf_exports":
            continue
        files.append(path)
    return sorted(files)


def load_selected_markdown(choice: str) -> tuple[str, str]:
    if choice == "Upload de arquivo":
        uploaded = st.file_uploader("Selecione um arquivo Markdown", type=["md", "markdown", "txt"])
        if uploaded is None:
            return "", ""
        return uploaded.name, uploaded.getvalue().decode("utf-8")

    available_files = list_markdown_files()
    if not available_files:
        st.warning("Nenhum arquivo Markdown foi encontrado no projeto.")
        return "", ""

    selected_path = st.selectbox(
        "Escolha um arquivo existente no projeto",
        available_files,
        format_func=lambda path: str(path.relative_to(ROOT)),
    )
    return selected_path.name, selected_path.read_text(encoding="utf-8")


def main() -> None:
    st.set_page_config(page_title="Markdown para PDF", page_icon="📄", layout="wide")
    st.title("Conversor de Markdown para PDF")
    st.write("Carregue um arquivo `.md`, visualize o conteudo e baixe a versao em `.pdf`.")

    source = st.radio("Origem do arquivo", ["Upload de arquivo", "Arquivo do projeto"], horizontal=True)
    filename, markdown_text = load_selected_markdown(source)

    if not markdown_text:
        st.info("Selecione um arquivo para habilitar a conversao.")
        return

    col1, col2 = st.columns([2, 1])
    with col1:
        st.subheader("Conteudo Markdown")
        st.text_area("Markdown", markdown_text, height=500, key="markdown_preview")

    with col2:
        default_name = Path(filename).stem or "documento"
        pdf_name = st.text_input("Nome do PDF", value=f"{default_name}.pdf")
        doc_title = st.text_input("Titulo interno do PDF", value=default_name.replace("_", " ").strip())

        if st.button("Gerar PDF", type="primary", use_container_width=True):
            pdf_bytes = markdown_to_pdf_bytes(markdown_text, title=doc_title)
            output_path = EXPORT_DIR / pdf_name
            output_path.write_bytes(pdf_bytes)
            st.session_state["pdf_bytes"] = pdf_bytes
            st.session_state["pdf_name"] = pdf_name
            st.session_state["output_path"] = str(output_path)

        if "pdf_bytes" in st.session_state:
            st.success(f"PDF gerado e salvo em `{st.session_state['output_path']}`.")
            st.download_button(
                label="Baixar PDF",
                data=st.session_state["pdf_bytes"],
                file_name=st.session_state["pdf_name"],
                mime="application/pdf",
                use_container_width=True,
            )

    st.subheader("Pre-visualizacao renderizada")
    st.markdown(markdown_text)


if __name__ == "__main__":
    main()
