export const LOOKS = [
  {
    id: "midnight",
    name: "Midnight Silk",
    tint: "#f4d0dc",
    image: "/looks/look-01.jpg",
    products: [
      { name: "Cowl silk slip", price: 228 },
      { name: "Gold hoop earrings", price: 58 },
      { name: "Strappy sandal", price: 146 },
    ],
  },
  {
    id: "rouge",
    name: "Rouge Tide",
    tint: "#f7cdc8",
    image: "/looks/look-02.jpg?v=2",
    products: [
      { name: "Red bandeau", price: 86 },
      { name: "Red high-waist short", price: 64 },
      { name: "Pointed heel", price: 158 },
    ],
  },
  {
    id: "gold",
    name: "Gold Hour",
    tint: "#f6e6c4",
    image: "/looks/look-03.jpg?v=2",
    products: [
      { name: "Champagne evening gown", price: 420 },
      { name: "Gold drop earrings", price: 72 },
      { name: "Nude heel", price: 138 },
    ],
  },
  {
    id: "sapphire",
    name: "Sapphire Set",
    tint: "#d5e3f8",
    image: "/looks/look-04.jpg?v=2",
    products: [
      { name: "Cobalt bandeau", price: 92 },
      { name: "Cobalt high-waist short", price: 68 },
      { name: "Silver heel", price: 168 },
    ],
  },
  {
    id: "stardust",
    name: "Stardust",
    tint: "#e4e2f6",
    image: "/looks/look-05.jpg",
    products: [
      { name: "Sequin mini", price: 298 },
      { name: "Sheer glove pair", price: 64 },
      { name: "Metallic heel", price: 172 },
    ],
  },
  {
    id: "pearl",
    name: "Pearl Veil",
    tint: "#f6efe4",
    image: "/looks/look-06.jpg",
    products: [
      { name: "Lace evening dress", price: 244 },
      { name: "Pearl strap set", price: 88 },
      { name: "Cream heel", price: 150 },
    ],
  },
  {
    id: "plum",
    name: "After Dark",
    tint: "#ecdbe8",
    image: "/looks/look-07.jpg?v=2",
    products: [
      { name: "Plum evening gown", price: 390 },
      { name: "Satin sash", price: 54 },
      { name: "Black heel", price: 160 },
    ],
  },
  {
    id: "velvet",
    name: "Noir Set",
    tint: "#f6d4e6",
    image: "/looks/look-08.jpg?v=2",
    products: [
      { name: "Black bandeau", price: 84 },
      { name: "Black high-waist short", price: 62 },
      { name: "Black sandal", price: 154 },
    ],
  },
  {
    id: "blush",
    name: "Blush Feather",
    tint: "#f8d8cc",
    image: "/looks/look-09.jpg",
    products: [
      { name: "Feather mini", price: 292 },
      { name: "Crystal choker", price: 76 },
      { name: "Nude heel", price: 142 },
    ],
  },
];

export function money(value) {
  return `$${value}`;
}

export function ringOffset(index, active, count = LOOKS.length) {
  let delta = index - active;
  if (delta > count / 2) delta -= count;
  if (delta < -count / 2) delta += count;
  return delta;
}
