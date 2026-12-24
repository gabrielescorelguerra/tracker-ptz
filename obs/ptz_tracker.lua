--[[ PTZ Tracker para OBS
Ferramentas > Scripts > + > este arquivo.
Abre o programa junto com o OBS, fecha junto, e cria teclas de atalho.
O painel (joystick, imagem, SEGUIR) entra como doca: Docas > Docas de navegador personalizadas,
com o endereço que aparece nas opções deste script. ]]
local obs = obslua
local PORT = 8080
local windows = package.config:sub(1, 1) == "\\"
local autostart, scene, on_scene = true, "", false
local hotkeys = {}
local root = script_path() .. "../"

-- ---------------------------------------------------------------- Windows
-- ShellExecuteW: abre sem piscar janela preta e aceita pastas com acento.
local ffi, shell, kernel
if windows then
  local ok, f = pcall(require, "ffi")
  if ok then
    ffi = f
    pcall(ffi.cdef, [[
      void* ShellExecuteW(void*, const wchar_t*, const wchar_t*, const wchar_t*, const wchar_t*, int);
      int MultiByteToWideChar(unsigned int, unsigned long, const char*, int, wchar_t*, int);
      unsigned long ExpandEnvironmentStringsW(const wchar_t*, wchar_t*, unsigned long);
    ]])
    shell, kernel = ffi.load("shell32"), ffi.C
  end
end

local function wide(s)
  local n = kernel.MultiByteToWideChar(65001, 0, s, -1, nil, 0)
  local b = ffi.new("wchar_t[?]", n)
  kernel.MultiByteToWideChar(65001, 0, s, -1, b, n)
  return b
end

local function run_windows(file, args, dir, show)
  local exe = ffi.new("wchar_t[2048]")
  kernel.ExpandEnvironmentStringsW(wide(file), exe, 2048)
  local r = shell.ShellExecuteW(nil, wide("open"), exe, args and wide(args) or nil,
                                dir and wide(dir) or nil, show and 1 or 0)
  return tonumber(ffi.cast("intptr_t", r)) > 32
end

-- ---------------------------------------------------------------- ações
local function send(action, extra)
  local body = '{"a":"' .. action .. '"' .. (extra or "") .. "}"
  local url = "http://127.0.0.1:" .. PORT .. "/api/do"
  if windows and ffi then
    run_windows("curl.exe", '-s -m 3 --noproxy * -H "Content-Type: application/json" -d "'
                .. body:gsub('"', '\\"') .. '" ' .. url)
  elseif not windows then
    os.execute("curl -s -m 3 --noproxy '*' -H 'Content-Type: application/json' -d '" .. body
               .. "' " .. url .. " >/dev/null 2>&1 &")
  end
end

local function start()
  local args = "-m ptztrack --no-browser --web-port " .. PORT
  if windows then
    if not ffi then
      obs.script_log(obs.LOG_WARNING, "Abra o programa pelo INICIAR.bat (este OBS não tem ffi)")
      return
    end
    if not run_windows("%LOCALAPPDATA%\\ptz-tracker\\venv\\Scripts\\pythonw.exe", args,
                       (root:gsub("/", "\\"))) then
      obs.script_log(obs.LOG_WARNING, "Não consegui abrir o PTZ Tracker. Rode o INSTALAR.bat primeiro.")
    end
  else
    local py = os.getenv("PTZ_PYTHON") or "python3"
    os.execute('cd "' .. root .. '" && ' .. py .. " " .. args .. " >/dev/null 2>&1 &")
  end
end

-- Endereço da doca: um arquivo local que espera o programa abrir. (Apontar direto para o
-- programa deixaria a doca numa página de erro quando o OBS abre antes dele.)
local function dock_url()
  local p = (script_path():gsub("\\", "/") .. "painel.html"):gsub("[^%w/:%._~%-]", function(c)
    return string.format("%%%02X", c:byte())
  end)
  return (p:sub(1, 1) == "/" and "file://" or "file:///") .. p
end

local function open_panel()
  local url = "http://localhost:" .. PORT
  if windows and ffi then run_windows(url, nil, nil, true) else os.execute("xdg-open " .. url .. " &") end
end

-- ---------------------------------------------------------------- OBS
local function on_event(ev)
  if ev == obs.OBS_FRONTEND_EVENT_SCENE_CHANGED and scene ~= "" then
    local src = obs.obs_frontend_get_current_scene()
    local now = src ~= nil and obs.obs_source_get_name(src) == scene
    obs.obs_source_release(src)
    if now ~= on_scene then
      on_scene = now
      send(now and "seguir" or "parar")
    end
  end
end

local KEYS = {
  { "ptz_alternar", "PTZ: Seguir / parar", function() send("alternar") end },
  { "ptz_seguir", "PTZ: Seguir", function() send("seguir") end },
  { "ptz_parar", "PTZ: Parar", function() send("parar") end },
}
for i = 1, 4 do
  KEYS[#KEYS + 1] = { "ptz_pos" .. i, "PTZ: Ir para a posição " .. i,
                      function() send("goto", ',"i":' .. (i - 1)) end }
end

function script_description()
  return "<b>PTZ Tracker</b>: a câmera segue o ministro sozinha.<br><br>"
      .. "<b>Para ter o painel dentro do OBS</b> (só uma vez): copie o <i>Endereço da doca</i> abaixo, "
      .. "abra o menu <i>Docas › Docas de navegador personalizadas</i>, escreva o nome PTZ, "
      .. "cole o endereço e aplique.<br><br>"
      .. "<b>Teclas de atalho</b>: <i>Configurações › Teclas de atalho</i>, procure por PTZ."
end

function script_properties()
  local p = obs.obs_properties_create()
  obs.obs_properties_add_text(p, "dock", "Endereço da doca", obs.OBS_TEXT_DEFAULT)
  obs.obs_properties_add_bool(p, "autostart", "Ligar e desligar junto com o OBS")
  local l = obs.obs_properties_add_list(p, "scene", "Seguir só nesta cena",
    obs.OBS_COMBO_TYPE_LIST, obs.OBS_COMBO_FORMAT_STRING)
  obs.obs_property_list_add_string(l, "Não usar (eu clico em SEGUIR)", "")
  for _, n in ipairs(obs.obs_frontend_get_scene_names() or {}) do obs.obs_property_list_add_string(l, n, n) end
  obs.obs_property_set_long_description(l, "Começa a seguir quando a cena entra no ar e para quando ela sai")
  obs.obs_properties_add_button(p, "b1", "Seguir / parar agora", function() send("alternar") return false end)
  obs.obs_properties_add_button(p, "b3", "Abrir painel no navegador", function() open_panel() return false end)
  obs.obs_properties_add_button(p, "b4", "Ligar o programa", function() start() return false end)
  return p
end

function script_defaults(s)
  obs.obs_data_set_default_bool(s, "autostart", true)
  obs.obs_data_set_default_string(s, "scene", "")
end

function script_update(s)
  autostart = obs.obs_data_get_bool(s, "autostart")
  scene = obs.obs_data_get_string(s, "scene")
  on_scene = false
end

function script_load(s)
  obs.obs_data_set_string(s, "dock", dock_url())    -- sempre o certo, mesmo se a pasta mudar
  for _, k in ipairs(KEYS) do
    local id = obs.obs_hotkey_register_frontend(k[1], k[2], function(down) if down then k[3]() end end)
    local a = obs.obs_data_get_array(s, k[1])
    obs.obs_hotkey_load(id, a)
    obs.obs_data_array_release(a)
    hotkeys[k[1]] = id
  end
  obs.obs_frontend_add_event_callback(on_event)
  if obs.obs_data_get_bool(s, "autostart") then start() end
end

-- O OBS descarrega os scripts ao fechar. A espera existe para o botão "recarregar scripts":
-- nesse caso o script volta em seguida e o programa continua aberto.
function script_unload()
  if autostart then send("quit", ',"wait":8') end
end

function script_save(s)
  for name, id in pairs(hotkeys) do
    local a = obs.obs_hotkey_save(id)
    obs.obs_data_set_array(s, name, a)
    obs.obs_data_array_release(a)
  end
end
