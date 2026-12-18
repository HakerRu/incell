const select = (selector) => document.querySelector(selector);
const form = select('#applicationForm');
const questionForm = select('#questionForm');
const feedbackForm = select('#feedbackForm');
const emptyResult = select('#emptyResult');
const decisionResult = select('#decisionResult');
const more = select('#more');
const resultStatus = select('#resultStatus');
const resultSection = select('#resultSection');

// Demo inputs in the same order as the form fields (no real applications).
const fields = ['MonthlyIncome', 'DebtRatio', 'NumberOfOpenCreditLinesAndLoans',
  'RevolvingUtilizationOfUnsecuredLines', 'NumberOfTimes90DaysLate', 'NumberOfTime30-59DaysPastDueNotWorse',
  'NumberOfTime60-89DaysPastDueNotWorse', 'NumberOfDependents', 'NumberRealEstateLoansOrLines'];
const scenarios = {
  high: [45000, 0.92, 9, 0.88, 2, 1, 1, 2, 1],
  low: [150000, 0.22, 3, 0.18, 0, 0, 0, 1, 1],
  borderline: [80000, 0.58, 6, 0.52, 0, 1, 0, 2, 1],
};
const decisionCopy = {
  'отказ': ['Отказ', 'В демо заявка отклонена', 'Модель оценила риск как высокий. Ниже указаны факторы, которые повлияли на результат.', 'reject'],
  'одобрение': ['Одобрено', 'В демо заявка одобрена', 'Это результат проверки моделью, а не предложение кредита.', 'approve'],
  'на рассмотрении': ['На рассмотрении', 'Решение пока не показано', 'Сейчас модель не показывает решение по этому сценарию. Реальному специалисту ничего не отправлено.', 'review'],
};
const stepLabels = {
  input_guard:'Проверка запроса', scoring:'Расчёт модели', policy:'Выбор открытых факторов',
  explanation:'Подготовка ответа', auditor:'Проверка объяснения', police:'Проверка перед показом',
};
let shown = null;
let revision = 0;
let session = null;
let questionPending = false;
const testToggle = select('#testModeToggle');
const askButton = questionForm.querySelector('button[type="submit"]');
const unavailable = 'Сервис не ответил. Проверьте, что локальный сервер запущен, и попробуйте ещё раз.';

function readApplication() {
  return Object.fromEntries([...new FormData(form)].map(([key, value]) => [key, value === '' ? null : Number(value)]));
}

function resetView(title = 'Начните с заявки', copy = 'Когда получите решение, здесь появятся его причины и подсказки для следующего шага.') {
  revision += 1;
  shown = null;
  emptyResult.hidden = false;
  decisionResult.hidden = true;
  more.hidden = true;
  select('#emptyTitle').textContent = title;
  select('#emptyCopy').textContent = copy;
  select('#answerBox').hidden = true;
  select('#answerMode').hidden = true;
  select('#feedbackStatus').hidden = true;
  select('#formError').hidden = true;
  questionForm.reset();
  feedbackForm.reset();
  select('#feedbackCard').open = false;
  showTrace([]);
}

async function postJson(path, data) {
  const response = await fetch(path, {
    method:'POST', headers:{ 'Content-Type':'application/json' }, body:JSON.stringify(data),
    signal:AbortSignal.timeout(20000),
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const error = new Error(String(response.status));
    error.data = payload;
    throw error;
  }
  return payload;
}

function renderSession(state) {
  session = state;
  if (!state) return;
  select('#testModeControl').hidden = !state.test_available;
  testToggle.checked = state.test_mode;
  select('#questionLimit').textContent = state.test_mode ? 'Вопросы без ограничений' : 'Осталось ' + state.remaining + ' из ' + state.limit;
  askButton.disabled = questionPending || (!state.test_mode && state.remaining === 0);
  select('#questionLimit').nextElementSibling.textContent = state.test_mode
    ? 'Только для этой локальной демонстрации.'
    : (state.remaining === 0 ? 'Лимит исчерпан. Он обновляется через 24 часа.' : 'Лимит на 24 часа для этого браузера.');
}

async function refreshSession() {
  try {
    const response = await fetch('/api/session', {signal:AbortSignal.timeout(6000)});
    if (response.ok) renderSession(await response.json());
  } catch (_) {
    select('#questionLimit').textContent = 'Не удалось получить лимит.';
  }
}

testToggle.addEventListener('change', async () => {
  testToggle.disabled = true;
  try {
    const state = await postJson('/api/test-mode', {enabled:testToggle.checked});
    renderSession(state);
    select('#testModeStatus').textContent = state.test_mode ? 'Тестовый режим включён.' : 'Тестовый режим выключен.';
  } catch (_) {
    testToggle.checked = Boolean(session?.test_mode);
    select('#testModeStatus').textContent = 'Режим не изменён. Попробуйте ещё раз.';
  } finally { testToggle.disabled = false; }
});
refreshSession();
document.addEventListener('visibilitychange', () => { if (!document.hidden) refreshSession(); });

function showTrace(steps) {
  const list = select('#traceList');
  select('#traceIntro').hidden = steps.length > 0;
  list.replaceChildren(...steps.map(({node, ms}) => {
    const item = document.createElement('li');
    const label = document.createElement('span');
    const time = document.createElement('span');
    label.textContent = stepLabels[node] || 'Обработка';
    time.textContent = new Intl.NumberFormat('ru', { maximumFractionDigits:1 }).format(ms) + ' мс';
    item.append(label, time);
    return item;
  }));
}

function answerSource(result) {
  return result.scorer === 'mock' ? 'Тестовый расчёт' : 'ML-модель · локальный расчёт';
}

function renderDecision(result, application) {
  const presentation = decisionCopy[result.decision];
  if (!presentation || !Array.isArray(result.reasons)) throw new Error('invalid contract');
  const [badge, title, copy, style] = presentation;
  const mocked = result.scorer === 'mock';
  select('#verdict').className = 'verdict ' + style;
  select('#resultBadge').textContent = mocked ? 'Тестовый расчёт' : badge;
  select('#resultTitle').textContent = mocked ? 'Основная модель недоступна' : title;
  select('#resultSubtitle').textContent = mocked ? 'Сервер использовал тестовую модель. Результат нельзя считать решением основной модели.' : copy;
  select('#resultMode').textContent = answerSource(result);
  const reasons = select('#reasonsList');
  reasons.replaceChildren(...result.reasons.map((reason, index) => {
    const item = document.createElement('li');
    item.className = 'reason';
    const rank = document.createElement('span');
    rank.className = 'rank';
    rank.textContent = index + 1;
    const desc = document.createElement('div');
    const name = document.createElement('strong');
    const meaning = document.createElement('p');
    name.textContent = reason.public_name;
    meaning.textContent = reason.description;
    desc.append(name, meaning);
    item.append(rank, desc);
    return item;
  }));
  select('#reasonsBlock').hidden = !result.reasons.length;
  const advice = (result.explanation || '').split(/\n\s*\n/).at(-1)?.trim() || '';
  const fallback = result.decision === 'отказ' && advice && advice !== result.explanation.trim() &&
    !advice.startsWith('Положительно на решение') ? advice : '';
  select('#nextStepText').textContent = fallback.replace(/^Что можно сделать:\s*/i, '') || (result.decision === 'отказ'
    ? 'Уточните один из факторов ниже, чтобы понять, что можно изменить в следующей заявке.'
    : 'В этом демо больше ничего оформлять не нужно. Ниже можно задать вопрос по результату.');
  select('#nextSteps').hidden = style === 'review' || mocked;
  shown = { application, decision:result.decision, factors:result.reasons.map((reason) => reason.public_name) };
  showTrace(result.trace || []);
  emptyResult.hidden = true;
  decisionResult.hidden = false;
  more.hidden = mocked;
  resultStatus.textContent = select('#resultTitle').textContent;
  select('#resultTitle').focus({ preventScroll:true });
  if (select('#resultTitle').getBoundingClientRect().top + 72 > innerHeight) {
    resultSection.scrollIntoView({block:'start'});
  }
}

function changeScenario(key) {
  fields.forEach((name, index) => { form.elements.namedItem(name).value = scenarios[key][index]; });
  document.querySelectorAll('[data-scenario]').forEach((button) => {
    button.setAttribute('aria-pressed', String(button.dataset.scenario === key));
  });
  resetView();
}

document.querySelectorAll('[data-scenario]').forEach((button) => button.addEventListener('click', () => changeScenario(button.dataset.scenario)));
form.addEventListener('input', () => {
  document.querySelectorAll('[data-scenario]').forEach((button) => button.setAttribute('aria-pressed','false'));
  if (shown || resultSection.getAttribute('aria-busy') === 'true') resetView('Данные изменились', 'Нажмите «Получить решение», чтобы пересчитать заявку.');
});
form.addEventListener('submit', async (event) => {
  event.preventDefault();
  resetView('Проверяем заявку', 'Решение появится, когда сервер закончит расчёт.');
  const current = revision;
  const application = readApplication();
  const button = form.querySelector('button[type="submit"]');
  button.disabled = true;
  button.firstElementChild.textContent = 'Проверяем…';
  resultSection.setAttribute('aria-busy','true');
  resultStatus.textContent = 'Проверяем заявку';
  try {
    const result = await postJson('/api/score', application);
    if (current === revision) renderDecision(result, application);
  } catch (error) {
    if (current !== revision) return;
    const note = select('#formError');
    note.textContent = error.message === '400' ? 'Некоторые данные не прошли проверку. Проверьте поля и попробуйте снова.' : unavailable;
    note.hidden = false;
    select('#emptyTitle').textContent = 'Решение не получено';
    select('#emptyCopy').textContent = 'Старый результат не показан. Можно повторить запрос.';
    resultStatus.textContent = 'Решение не получено';
  } finally {
    button.disabled = false;
    button.firstElementChild.textContent = 'Получить решение';
    resultSection.setAttribute('aria-busy','false');
  }
});

document.querySelectorAll('.question-chips button').forEach((button) => button.addEventListener('click', () => {
  const field = select('#questionInput'); field.value = button.textContent; field.focus();
}));
questionForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!shown || questionPending || (session?.remaining === 0 && !session.test_mode)) return;
  const question = select('#questionInput').value.trim();
  if (!question) return;
  const answer = select('#answerBox');
  const mode = select('#answerMode');
  const current = revision;
  questionPending = true;
  askButton.disabled = true;
  answer.hidden = false;
  answer.classList.remove('error');
  mode.hidden = true;
  answer.textContent = 'Готовим ответ…';
  try {
    const result = await postJson('/api/ask', { application:shown.application, question });
    renderSession(result.session);
    if (current !== revision) return;
    answer.textContent = result.answer;
    mode.textContent = result.answer_label;
    mode.hidden = false;
  } catch (error) {
    if (error.data?.session) renderSession(error.data.session);
    if (current !== revision) return;
    answer.textContent = error.message === '429' ? 'Лимит вопросов для этого браузера исчерпан.' : unavailable;
    answer.classList.add('error');
    if (!error.data?.session) refreshSession();
  } finally {
    questionPending = false;
    askButton.disabled = Boolean(session && !session.test_mode && session.remaining === 0);
  }
});

feedbackForm.addEventListener('submit', async (event) => {
  event.preventDefault();
  if (!shown) return;
  const status = select('#feedbackStatus');
  const current = revision;
  const button = feedbackForm.querySelector('button[type="submit"]');
  button.disabled = true;
  status.hidden = true;
  status.classList.remove('error');
  try {
    await postJson('/api/feedback', { ...Object.fromEntries(new FormData(feedbackForm)),
      decision:shown.decision, factors:shown.factors });
    if (current !== revision) return;
    feedbackForm.reset();
    status.textContent = 'Спасибо, оценка сохранена на этом компьютере.';
  } catch (_) {
    if (current !== revision) return;
    status.textContent = 'Сохранить оценку не удалось. Попробуйте ещё раз.';
    status.classList.add('error');
  } finally {
    button.disabled = false;
    if (current === revision) status.hidden = false;
  }
});

select('#traceToggle').addEventListener('click', (event) => {
  const panel = select('#tracePanel');
  panel.hidden = !panel.hidden;
  event.currentTarget.setAttribute('aria-expanded', String(!panel.hidden));
  if (!panel.hidden) select('#traceHeading').focus();
});
