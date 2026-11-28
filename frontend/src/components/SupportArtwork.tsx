/** 在客服页面中复用原创的客服场景插画。 */

/** className 由调用页面控制插画的尺寸和位置；装饰插画不重复朗读。 */
export function SupportArtwork({ className }: { className?: string }) {
  return <img className={className} src={`${import.meta.env.BASE_URL}aiden-support.svg`} width="360" height="215" alt="" />;
}
