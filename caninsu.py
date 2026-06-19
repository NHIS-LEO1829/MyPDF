import fitz
import streamlit as st
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. 페이지 설정 및 환경 변수(.env) 로드
st.set_page_config(page_title="암보험 AI 비서", page_icon="📑", layout="centered")
load_dotenv()

st.title("📑 암보험 약관 분석 AI 비서")
st.write("PDF 약관을 기반으로 궁금한 점을 답변해 드립니다.")

# 2. 데이터 로드 및 Vector DB 생성 (캐싱 처리로 속도 및 비용 최적화)
@st.cache_resource
def init_vectorstore():
    # PDF 파일 열기
    pdf_doc = fitz.open("9회주는 암보험Plus_해약환급금 미지급형.pdf")

    # 텍스트 추출
    text = ""
    for page in pdf_doc:
        text += (page.get_text())
        text += '\n\n'

    # 텍스트 쪼개기 (청킹)
    text_splitters = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=50)
    chunks = text_splitters.split_text(text)

    # 임베딩 후 벡터 DB 저장
    vectorstore = FAISS.from_texts(
        chunks, 
        OpenAIEmbeddings(model="text-embedding-3-large")
    )
    return vectorstore

# 상태 메시지를 보여주며 백엔드 준비
with st.spinner("보험 약관 문서를 읽고 분석하는 중입니다... 잠시만 기다려주세요."):
    vectorstore = init_vectorstore()
st.success("✅ 약관 분석 완료! 질문할 준비가 되었습니다.")

st.divider()

# 3. 사용자 질문 입력 화면 UI
query = st.text_input(
    "질문을 입력하세요:", 
    placeholder="예: 암 보험의 월 납입해야 할 보험료가 얼마야?",
    value="암 보험의 월 납입해야 할 보험료가 얼마야?"
)

# 4. 답변 생성 및 실행 버튼
if st.button("질문하기", type="primary"):
    if query.strip() == "":
        st.warning("질문을 입력해주세요!")
    else:
        with st.spinner("AI가 약관에서 답변을 찾는 중입니다..."):
            # 벡터 DB에서 유사도 높은 문장 10개 가져오기
            docs = vectorstore.similarity_search_with_score(query, k=10)

            # 컨텍스트 병합
            context = ""
            for i in docs:
                context += (i[0].page_content)
                context += "\n\n"

            # LLM 설정 (gpt-5.5 모델 사용 지정)
            llm = ChatOpenAI(temperature=0, model='gpt-5.5')

            # 프롬프트 템플릿 정의
            prompt_text = """다음 배경 지식을 사용해서 질문에 대답해 주세요.

배경지식
{context}
============
질문
{question}"""
            prompt = ChatPromptTemplate.from_template(prompt_text)

            # 체인 연결 및 실행
            chain = prompt | llm | StrOutputParser()
            inputs = {"context": context, 'question': query}

            response = chain.invoke(inputs)

            # 5. 결과 화면 출력
            st.divider()
            st.subheader("🤖 AI 비서의 답변")
            st.info(response)

            # (선택 사항) AI가 참고한 약관 내용도 접은 메뉴로 볼 수 있게 추가
            with st.expander("🔍 AI가 참고한 약관 본문 보기"):
                st.write(context)
