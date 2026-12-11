let currentChat = 'fastapi';
const chats = {
    fastapi: '',
    cv: ''
}
const history = {
    fastapi: [],
    cv: []
};

const moveSlider = type => {
    const tab = document.getElementById(type === 'fastapi' ? 'tab-fastapi' : 'tab-cv');
    const slider = document.getElementById('slider');
    slider.style.left = tab.offsetLeft + 'px';
    slider.style.width = tab.offsetWidth + 'px';
}

moveSlider(currentChat);
window.addEventListener('load', () => moveSlider(currentChat));
window.addEventListener('resize', () => moveSlider(currentChat));

const setChat = (type) => {
    moveSlider(type)

    chats[currentChat] = document.getElementById('chat').innerHTML;
    currentChat = type;
    document.getElementById('tab-fastapi').classList.toggle('active', type === 'fastapi');
    document.getElementById('tab-cv').classList.toggle('active', type === 'cv');

    document.getElementById('chat').innerHTML = chats[type];
    document.getElementById('q').placeholder =
        type === 'fastapi'
            ? '¿Cómo se define un endpoint POST?'
            : 'Pregunta sobre mi CV o pega una oferta...'
}

const scrollToBottom = () => {
    const chat = document.getElementById("chat");
    chat.scrollTop = chat.scrollHeight;
}

const ask = async (event) => {
    event.preventDefault();
    const input = document.getElementById("q");
    const question = input.value;
    if (!question) return;

    const chat = document.getElementById("chat");
    chat.innerHTML += `<p class="user">${question}</p>`;
    input.value = "";
    chat.innerHTML += `<p class="bot">Pensando...</p>`;

    history[currentChat].push({role: 'user', content: question});

    const endpoint = currentChat === 'fastapi' ? '/api/fastapi-rag' : '/api/cv-rag'
    const r = await fetch(endpoint, {
        method: "POST",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({
            question,
            history: history[currentChat]
        }),
    });

    const data = await r.json();
    chat.lastElementChild.remove();

    if (!r.ok) {
        chat.innerHTML += `<p class="bot">Error: ${data.detail || "falló la llamada"}</p>`;
        scrollToBottom();
        return;
    }

    history[currentChat].push({role:'assistant', content: data.answer})

    chat.innerHTML += `<p class="bot">${data.answer}</p>
        <p class="sources">Fuentes: ${data.sources.join(", ")}</p>`;
    scrollToBottom();
}