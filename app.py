
import streamlit as st
import requests
import json
import pandas as pd

st.set_page_config(
    page_title="HearDecode AI",
    page_icon="🎧",
    layout="wide"
)

API_URL = "http://127.0.0.1:7861"

STATUS_NAMES = {
    "active_complaint": "Aktif şikâyet",
    "no_complaint": "Şikâyet yok",
    "past_only": "Geçmiş şikâyet",
    "uncertain": "Belirsiz şikâyet",
    "out_of_scope": "Kapsam dışı",
    "present": "Mevcut",
    "negated": "Olumsuzlanmış",
    "past": "Geçmiş"
}

ENVIRONMENT_NAMES = {
    "home_tv": "Televizyon izleme",
    "phone": "Telefon görüşmesi",
    "music": "Müzik",
    "restaurant": "Restoran",
    "cafe": "Kafe",
    "shop": "Mağaza",
    "bus": "Otobüs",
    "meeting": "Toplantı",
    "kitchen": "Mutfak",
    "family_gathering": "Aile ortamı",
    "street": "Sokak",
    "outdoor": "Açık alan",
    "home": "Ev",
    "walking": "Yürüyüş",
    "crowd": "Kalabalık",
    "conversation": "Konuşma"
}

EXPRESSION_NAMES = {
    "metaphorical": "Metafor",
    "simile": "Benzetme",
    "direct": "Doğrudan ifade"
}

with st.sidebar:

    st.title("HearDecode AI")

    st.caption("Sürüm 1.0")

    st.subheader("Proje hakkında")

    st.write(
        "Doğal Dil İşlemeye Giriş "
        "dönem projesi"
    )

    st.write(
        "5.000 örneklik Türkçe "
        "sentetik veri seti"
    )

    st.divider()

    st.subheader("Sistem bağlantısı")

    try:

        health = requests.get(
            f"{API_URL}/health",
            timeout=3
        )

        health.raise_for_status()

        st.success("Analiz motoru hazır")

        st.caption(
            health.json().get("model", "")
        )

    except requests.RequestException:

        st.error("Analiz motoruna ulaşılamadı.")

    st.divider()

    st.caption(
        "Akademik araştırma prototipidir. "
        "Klinik tanı veya tedavi amacı taşımaz."
    )


st.title("HearDecode AI")

st.markdown(
    "### İşitsel metaforların doğal dil işleme "
    "ile analizi"
)

st.write(
    "Günlük dilde ifade edilen işitsel şikâyetleri "
    "yapılandırılmış odyolojik kavramlara dönüştürür."
)

examples = [
    "Sesler teneke kutudan geliyormuş gibi oluyor.",
    "Kalabalıkta insanların söylediklerini seçemiyorum.",
    "Kendi sesim kafamın içinde yankılanıyor.",
    "Eskiden sesler çok rahatsız ediciydi ama artık değil.",
    "Cihazımı kullanırken herhangi bir sorun yaşamıyorum."
]

selected_example = st.selectbox(
    "Sentetik örnek metin seçiniz",
    examples
)

if st.button("Örneği yükle"):

    st.session_state["input_text"] = selected_example

    st.session_state.pop(
        "analysis_result",
        None
    )

with st.form("analysis_form"):

    user_text = st.text_area(
        "İşitsel şikâyet metni",
        key="input_text",
        height=130,
        max_chars=2000,
        placeholder=(
            "Analiz etmek istediğiniz "
            "örnek şikâyeti yazınız..."
        )
    )

    submitted = st.form_submit_button(
        "Metni analiz et",
        type="primary"
    )

if submitted:

    st.session_state.pop(
        "analysis_result",
        None
    )

    if not user_text.strip():

        st.warning("Lütfen bir metin giriniz.")

    else:

        with st.spinner("Metin analiz ediliyor..."):

            try:

                response = requests.post(
                    f"{API_URL}/analyze",
                    json={"text": user_text},
                    timeout=120
                )

                result = response.json()

                if response.status_code == 200:

                    st.session_state[
                        "analysis_result"
                    ] = result

                else:

                    st.error(
                        result.get(
                            "error",
                            "Analiz gerçekleştirilemedi."
                        )
                    )

            except requests.RequestException:

                st.error(
                    "Analiz motoruyla bağlantı kurulamadı."
                )


if "analysis_result" in st.session_state:

    result = st.session_state["analysis_result"]

    annotations = result.get("annotations", [])

    active_labels = result.get("active_labels", [])

    status = result.get("record_status", "")

    st.divider()

    st.header("Analiz sonuçları")

    st.caption("Analiz edilen metin")

    st.write(result.get("text", ""))

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Şikâyet durumu",
        STATUS_NAMES.get(status, status)
    )

    col2.metric(
        "Aktif kategori",
        len(active_labels)
    )

    col3.metric(
        "Tespit edilen kanıt",
        len(annotations)
    )

    if result.get("modules_agree"):

        st.success(
            "Kategori ve kanıt modülleri uyumlu."
        )

    else:

        st.warning(
            "Kategori ve kanıt modülleri "
            "farklı sonuçlar üretti."
        )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Kategoriler",
        "Odyolojik kavramlar",
        "Metafor ve kanıtlar",
        "JSON çıktısı"
    ])

    with tab1:

        category_rows = []

        for item in result.get(
            "category_predictions", []
        ):

            category_rows.append({
                "Kategori": item["category_name"],
                "Model skoru": item["score"]
            })

        if category_rows:

            st.dataframe(
                pd.DataFrame(category_rows),
                hide_index=True
            )

        else:

            st.info(
                "Eşik üzerinde aktif kategori bulunamadı."
            )

        st.caption(
            "Model skorları klinik kesinlik "
            "ölçüsü değildir."
        )

    with tab2:

        concept_rows = []

        for item in annotations:

            environment = item.get("environment")

            concept_rows.append({
                "Kategori": item.get("category_name"),
                "Odyolojik kavram": item.get("concept"),
                "Kavram kodu": item.get("concept_code"),
                "Durum": STATUS_NAMES.get(
                    item.get("assertion"),
                    item.get("assertion")
                ),
                "Bağlam": ENVIRONMENT_NAMES.get(
                    environment,
                    environment or "Belirtilmemiş"
                ),
                "Anlamsal benzerlik": item.get(
                    "concept_similarity"
                )
            })

        if concept_rows:

            st.dataframe(
                pd.DataFrame(concept_rows),
                hide_index=True
            )

        else:

            st.info("Eşleştirilen kavram bulunamadı.")

        st.caption(
            "Anlamsal benzerlik skoru bir tanı "
            "olasılığı değildir."
        )

    with tab3:

        if not annotations:

            st.info("Şikâyet kanıtı tespit edilmedi.")

        for item in annotations:

            evidence = item.get("evidence_span", {})

            with st.container(border=True):

                st.subheader(
                    item.get("concept", "Kavram")
                )

                st.markdown("**Kanıt ifadesi**")

                st.code(
                    evidence.get("text", ""),
                    language=None
                )

                st.caption(
                    f"Karakter konumu: "
                    f"{evidence.get('start')}–"
                    f"{evidence.get('end')}"
                )

                metaphors = item.get(
                    "metaphor_spans", []
                )

                for metaphor in metaphors:

                    expression = metaphor.get(
                        "expression_type"
                    )

                    st.markdown(
                        "**" + EXPRESSION_NAMES.get(
                            expression,
                            "Mecazlı ifade"
                        ) + "**"
                    )

                    st.info(
                        metaphor.get("text", "")
                    )

        unmatched = result.get(
            "unmatched_metaphors", []
        )

        if unmatched:

            st.subheader(
                "Kanıtla eşleşmeyen mecazlı ifadeler"
            )

            st.json(unmatched)

    with tab4:

        st.json(result)

        json_output = json.dumps(
            result,
            ensure_ascii=False,
            indent=2
        )

        st.download_button(
            label="Analiz sonucunu JSON olarak indir",
            data=json_output,
            file_name="HearDecode_Analysis.json",
            mime="application/json"
        )

st.divider()

st.caption(
    "HearDecode AI v1.0 | Türkçe NLP araştırma prototipi | "
    "Sentetik verilerle geliştirilmiştir."
)
